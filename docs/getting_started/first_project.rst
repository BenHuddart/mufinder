Your first project
==================

This tutorial takes a new project from an empty folder to pinned muon
stopping sites in CoF₂, with an estimate of the local field the muon feels at
the lowest one. Each stage is a short route through one page of the
application. The linked user-guide page explains every control and option on
it, and :doc:`/user_guide/examples/cof2` follows the same project through the
same stages and compares its numbers with the literature.

The stages follow the order of the project navigator:

1. `Create a project and set up CASTEP`_
2. `Import the host structure`_
3. `Save a supercell`_
4. `Converge the cutoff and k-point grid`_
5. `Optional: relax the pristine host`_
6. `Optional: a first look with the UEP`_
7. `Generate candidate sites and relax them`_
8. `Find the distinct sites and pin them`_
9. `Estimate the local field`_

Before you start
----------------

- **MuFinder installed.** See :doc:`/getting_started/installation`.
- **CASTEP.** A CASTEP executable on this computer, or an HPC cluster that can
  run it. MuFinder does not include CASTEP.
- **A structure file for CoF₂.** A CIF of rutile CoF₂ from a structure
  database will do. The screenshots use its six-atom unit cell, two Co and
  four F.

.. note::

   The screenshots come from a CoF₂ project in which no calculation ran
   CASTEP. Its outputs are synthetic, written so that MuFinder's analysis of
   them reproduces published values, and the convergence sweep data are
   illustrative. Your own calculations will give values of their own.

Create a project and set up CASTEP
----------------------------------

1. Start MuFinder (``python -m mufinder.main``, or ``mufinder`` for a source
   install).
2. Choose ``File > New project…`` (or click ``Create new project`` on the welcome
   page). Enter a ``Name`` and a ``Location``, which starts at the last location
   you used; ``Browse…`` picks another. The dialog shows the
   ``<location>/<name>.mufinder`` folder it will create, and says why when
   ``Create`` is unavailable: no name yet, or that folder already exists and is
   not empty. ``Create`` makes the folder and
   opens the project home, with the project navigator on the left and the
   ``Job Dashboard`` at the bottom.
3. Open ``Setup > CASTEP…`` and install a keyword catalog: pick the target in
   ``Generate from`` and click ``Generate``, or click ``Use existing file…`` if
   you already have a ``castep_keywords.json``.

   .. figure:: ../_generated/screenshots/castep_setup_dialog.webp
      :alt: The Setup > CASTEP dialog: the optional local CASTEP paths at the
            top, then the keyword catalog with a warning that none is loaded
            and the controls to generate one or use an existing file.

      ``Setup > CASTEP`` before a catalog is installed.

4. To run on this computer, fill in ``CASTEP executable`` and ``MPI launcher``
   in the same dialog (``Auto-detect`` searches for ``mpirun``). Each path is
   saved as you finish editing it; click ``Close`` when done.
5. To run on a cluster instead, open ``Setup > HPC clusters…``, select the
   built-in SCARF or Redwood profile or add your own, and enter your
   ``Username``. The built-in profiles ship without one, and submission refuses
   a cluster that has no username.

.. figure:: ../_generated/screenshots/cluster_setup_dialog.webp
   :alt: The Remote Cluster Connections dialog with the built-in SCARF profile
         selected on the Connection tab.

   ``Setup > HPC clusters`` with the built-in SCARF profile selected.

When the catalog is installed the status bar reads ``CASTEP keywords:``
followed by the CASTEP version. The details, including what happens without a
catalog, are in :doc:`/getting_started/castep_setup`; cluster profiles are
described under *Running on a cluster* in :doc:`/getting_started/running_jobs`.

The project home says what the project has found and where you left off.
Select ``Project Home`` at the top of the project navigator at any point to come back to
it (see :doc:`/user_guide/project_home`).

.. figure:: ../_generated/screenshots/project_home.webp
   :alt: The project home of a CoF2 project: the navigator beside where you left
         off, the pinned muon sites, the cell survey and the recent activity.

   The project home of the CoF₂ project once its muon sites are pinned and a
   phonon calculation has run.

Import the host structure
-------------------------

1. Select ``Host Structure`` in the project navigator.
2. Click ``Load structure…`` and choose your CoF₂ file.
3. Check the facts card under ``Active host``, the atom table and the 3D
   viewer: formula ``Co2F4``, 6 atoms and space group ``P4₂/mnm (136)``, two
   ``Co`` and four ``F`` atoms in the unit cell.
4. CoF₂ is an antiferromagnet, with the corner and body-centre Co moments
   antiparallel. Enter ``3`` and ``-3`` in the ``Spin (ħ/2)`` column for
   the Co at (0, 0, 0) and the Co at (½, ½, ½), and leave the F at zero.

.. figure:: ../_generated/screenshots/host_structure_page.webp
   :alt: The Host Structure page with CoF2 loaded: two Co and four F in the
         atom table, Spin (ħ/2) +3 and -3 on the two Co, and the cell viewed
         down a with antiparallel spin arrows.

   The CoF₂ host with its two antiparallel Co sublattices.

The imported structure becomes the active host, which every later stage works
on. The spins are the starting order of every calculation that runs
spin-polarised: set ``Spin Polarized`` to ``True`` in a row's parameters for
CoF₂. See :doc:`/user_guide/host_structure`.

Save a supercell
----------------

A muon relaxation needs a cell large enough that the muon does not interact
with its own periodic images.

1. On the ``Host Structure`` page, click ``Supercell editor…``.
2. Click ``New``, then ``Suggest…``. The suggestions list diagonal supercells
   with their atom count and minimum image distance, and mark one
   ``(Recommended)``.

   .. figure:: ../_generated/screenshots/supercell_suggestions.webp
      :alt: The supercell suggestions for CoF2: three diagonal cells, the 3x3x3
            cell highlighted as recommended.

      The suggestions for CoF₂: no cell under 200 atoms reaches 10 Å.

3. Highlight a cell and click ``Use this supercell``. The preview and the
   facts card above it show the result: the matrix, the atom count, the image
   distance and the cell lengths.
4. Name it and click ``Save``. It appears in ``Saved Supercells``.

.. figure:: ../_generated/screenshots/supercell_editor.webp
   :alt: The Supercell Editor with the saved CoF2 2x2x2 supercell of 48 atoms
         selected and its preview viewed down a.

   The saved ``CoF2 2x2x2`` supercell.

The relaxations in the later screenshots ran in a 2x2x2 supercell (48 atoms),
the cell of the MuFinder paper, which keeps the example cheap; follow the
``(Recommended)`` cell for production work. See :doc:`/user_guide/supercells`
(*Suggesting a supercell*).

Converge the cutoff and k-point grid
------------------------------------

Every later calculation inherits the project's XC functional, cutoff energy
and k-point grid, so settle them first.

1. Select ``Cutoff Energy`` under ``Convergence Testing``. On the ``Project
   defaults`` strip click ``Edit…``, choose an ``XC functional`` (the
   screenshots use ``PBE``) and click ``OK``.
2. Leave ``Single unit cell`` selected in the ``Simulation cell`` drop-down.
3. Click ``Generate from range…`` and accept ``Start (eV)``, ``Stop (eV)``
   and ``Step (eV)``, or change them.

   .. figure:: ../_generated/screenshots/cutoff_convergence_page.webp
      :alt: The Cutoff Convergence page with six cutoff rows from 300 to 800 eV
            ready to run.

      Six cutoffs from 300 to 800 eV, ready to run.

4. Click ``Run all locally`` or ``Run all on cluster`` and fill in the
   submission dialog. Each row's ``Status`` follows its job, and the ``Job
   Dashboard`` at the bottom of the window lists them too.

   .. figure:: ../_generated/screenshots/local_submission_dialog.webp
      :alt: The local submission dialog headed 'Run 6 Cutoff Energy jobs', with
            cores per job and jobs at once.

      The local submission dialog for the six cutoff rows.

5. When the rows have completed, click ``Examine cutoff convergence``, then
   ``Analyse convergence``, then the ``Set <value> eV as project default
   cutoff`` button.
6. Select ``K-Point Grid``, click ``Generate from spacing…`` and accept the
   ``Minimum spacing (Å⁻¹)``. The new rows use the cutoff you just adopted.

   .. figure:: ../_generated/screenshots/kpoint_convergence_page.webp
      :alt: The K-Point Convergence page with the grids generated for CoF2 down
            to 0.04 Å⁻¹.

      The grids generated for CoF₂ down to a spacing of 0.04 Å⁻¹.

7. Run them, then click ``Examine K-point convergence``, ``Analyse
   convergence`` and ``Set <grid> as project default k-point grid``.
8. Select ``Convergence Testing`` to check both adopted values and their
   pinned plots.

.. figure:: ../_generated/screenshots/convergence_overview.webp
   :alt: The Convergence Testing overview with 600 eV and a 4 x 4 x 6 grid
         adopted as project defaults and their pinned convergence plots.

   The adopted defaults with their pinned plots, here 600 eV and a 4 × 4 × 6
   grid; the sweep data are illustrative.

If no value is recommended, the result line says which criterion did not
converge; extend the sweep and analyse again. Submitting jobs, the submission
dialogs and the dashboard are described in
:doc:`/getting_started/running_jobs`; the sweeps, the examiner and the
figures of both pages are in :doc:`/user_guide/convergence_testing`.

Optional: relax the pristine host
---------------------------------

Relaxing CoF₂ without a muon shows how well the functional reproduces the
experimental lattice.

1. Select ``Pristine Relaxation`` and click ``Add job``.
2. Leave the row's ``Supercell`` at ``Unit cell`` and ``Fix cell`` clear, so
   the lattice relaxes as well as the atoms. Set ``Spin Polarized`` to ``True``
   in the row's parameters.
3. Click ``Run all locally`` or ``Run all on cluster``.
4. When the job completes, read the relaxed ``a (Ang)``, ``b (Ang)`` and
   ``c (Ang)``, each with its change against the host.

   .. figure:: ../_generated/screenshots/pristine_relaxation_page.webp
      :alt: The Pristine Relaxation page with one completed variable-cell
            relaxation of CoF2 and its relaxed lattice lengths.

      The pristine relaxation of CoF₂, from a synthetic CASTEP output.

5. Click ``Generate comparison table…``, leave the completed job ticked under
   ``Include``, keep or edit the ``Comparison table label`` and click ``OK``.

.. figure:: ../_generated/screenshots/comparison_job_dialog.webp
   :alt: The Generate Comparison Table dialog with one completed CoF2
         pristine relaxation ticked and its relaxed lattice lengths.

   ``Generate comparison table`` with the pristine relaxation ticked.

.. figure:: ../_generated/screenshots/comparison_table.webp
   :alt: A comparison table of the CoF2 host against one relaxed cell,
         grouped into lattice, displacement and symmetry metrics.

   The CoF₂ host compared with that relaxation.

The table is saved under ``Pristine Relaxation`` in the navigator. This
tutorial keeps the imported structure as the active host. See
:doc:`/user_guide/pristine_relaxation` for the workflow and for reading the
metrics.

Optional: a first look with the UEP
-----------------------------------

The ``UEP`` stage estimates where a positive muon sits from one CASTEP
calculation of the host charge density, much more cheaply than relaxing
candidates one by one.

1. Select ``UEP`` and click ``Add job``. Leave ``Supercell`` at ``Unit cell``
   and set ``Spin Polarized`` to ``True`` in the row's parameters.
2. Click ``Run all locally`` or ``Run all on cluster``.

   .. figure:: ../_generated/screenshots/uep_page.webp
      :alt: The UEP page with one completed source job on the CoF2 host and its
            Open analysis button.

      The completed UEP source job on CoF₂. Its charge density is a model
      density, not a CASTEP result.

3. When the job completes, click ``Open analysis`` in its ``Analysis`` column.
4. On the ``Batch search`` tab, accept the values shown and click ``Run
   batch search``. The table fills when the search ends.

   .. figure:: ../_generated/screenshots/uep_batch_search.webp
      :alt: The UEP analysis window's Batch Search tab after twelve random starts,
            with the twelve minima grouped into one site.

      The batch search after twelve random starts: every start reached one site.

The table lists the distinct sites as soon as the search ends, and their
representatives can seed the ``UEP sites`` generation method in
the next stage. The UEP leaves the host atoms where they are, so in CoF₂ it
misses the displacements around a positive muon; the relaxations below do not.
See :doc:`/user_guide/uep_workflow`.

Generate candidate sites and relax them
---------------------------------------

Candidate sites are starting positions for full CASTEP relaxations, one muon
per relaxation.

1. Select ``Generation`` under ``Muon Sites``. In ``Generation Setup`` choose
   ``Attach muon to element``, pick ``F`` as the ``Element``, set ``Muons per
   atom`` to ``1`` and click ``Generate sites``. Each of the four F gets one
   start 1.0 Å away.
2. Choose ``Random generation``, select ``Number of initial positions``, enter
   ``6`` and click ``Generate sites`` again. The rows are added to the table.
3. Select all the rows to see them in ``Preview Muon Sites``.

   .. figure:: ../_generated/screenshots/site_generation_page.webp
      :alt: The Generation page listing four Attached-F sites and six random
            sites, all selected and marked in the CoF2 cell.

      Four F-attached and six random starts, all selected.

4. Click ``Create jobs from selected…`` (or clear the selection and click
   ``Create relaxation jobs…`` to stage every unstaged start for the active
   host). In ``Choose charge state`` keep ``Positive muon`` and accept. The
   staged rows show ``Staged (μ⁺)`` in the ``State`` column.

   .. figure:: ../_generated/screenshots/charge_state_dialog.webp
      :alt: The Choose Charge State dialog for ten selected initial positions,
            with Both charge states chosen.

      ``Choose charge state`` for the ten starts. The figure has ``Both charge
      states`` chosen, which relaxes every start as muonium too; this tutorial
      follows the positive muon.

5. Select ``Relaxations`` and open the ``Positive muon`` tab. Select every row
   and pick your saved supercell in one row's ``Supercell`` drop-down; when
   asked, apply it to all the selected rows. Further starts staged on this host
   will inherit that supercell automatically.
6. Click ``Configure selected parameters…`` to check the CASTEP settings and
   set ``Spin Polarized`` to ``True``. The rows inherit the project defaults,
   with an equivalent-density k-point grid for the supercell.
7. Click ``Run all locally`` or ``Run all on cluster``. The ``Job Dashboard``
   shows each running relaxation's geometry-optimisation progress.
8. When the rows complete, compare the ``Initial`` and ``Final`` positions and
   the ``Total Energy (eV)``.

.. figure:: ../_generated/screenshots/muon_relaxations_page.webp
   :alt: The Relaxations page, Positive muon tab, with ten completed CoF2
         relaxations, their initial and final positions and total energies.

   The ten positive-muon relaxations, from synthetic outputs.

Staged rows and their configuration are written to disk when you choose
``File > Save project``, so save the project now. The other generation methods
are in :doc:`/user_guide/site_generation`; watching and recovering jobs is
covered under :ref:`geometry-optimisation-progress` and
:ref:`job-failure-reasons`.

Find the distinct sites and pin them
------------------------------------

Several starts usually relax to the same site. An analysis workspace groups
the relaxed positions into distinct sites.

1. In the ``Positive muon`` tab of ``Relaxations``, select the completed rows
   and click ``Create analysis workspace from selection``. Enter a ``Workspace
   name`` and accept. The workspace opens under ``Analysis``.

   .. figure:: ../_generated/screenshots/relaxation_analysis_workspace.webp
      :alt: The Positive muon sites workspace with ten relaxations clustered into
            4c, 4d and 8i sites at 0, 0.34 and 0.82 eV.

      The workspace after clustering: the 4c site and two higher sites.

2. Click ``Clustering…``. Choose ``Connected Components`` as the
   ``Method``, click ``Scan tolerances`` and choose a ``Distance tolerance (Å)``
   on a plateau of the cluster-count curve, then click ``Apply clustering``.

   .. figure:: ../_generated/screenshots/relaxation_clustering_dialog.webp
      :alt: The Clustering dialog with Connected Components at 0.25 A: a graph of
            seven, one and two linked sites, the cluster-count plot and the
            clustered-sites table with 4c, 4d and 8i Wyckoff assignments.

      Connected components at 0.25 Å.

3. Read the clustered sites, ordered by energy relative to the lowest, each
   with its fitted Wyckoff label.
4. Click ``Analyse displacements``, choose the lowest-energy relaxed site as
   the ``Muon site`` and the imported host as the ``Comparison host`` to see
   how far the neighbours moved.

   .. figure:: ../_generated/screenshots/displacement_analysis_dialog.webp
      :alt: The Analyse Displacements dialog for the 4c site: two F at 1.70 A
            displaced by -0.50 and -0.57 A, two Co at 2.35 A by +0.14 and +0.17 A.

      The two nearest F move in by about half an ångström around the 4c site.

5. Click ``Pin to summary``, then select ``Muon Sites`` in the navigator. The
   ``Positive muon`` card ranks the distinct sites by relative energy.
6. Choose ``File > Save project``: workspaces are kept until the project is
   saved.

.. figure:: ../_generated/screenshots/muon_sites_summary.webp
   :alt: The Muon Sites summary with three positive-muon sites (4c, 4d, 8i)
         and two muonium sites (8i, 4d) pinned.

   The pinned sites. The example project also relaxed the starts as muonium,
   which fills the second card.

The pinned sites are what Magnetic Fields and Energy Barriers list by
default, and what ``Add sites…`` on Quantum Corrections and Hyperfine Coupling
offers ticked. ``Open in Analysis →`` returns to the workspace.
Clustering methods, Wyckoff assignment and displacement analysis are in
:doc:`/user_guide/structural_relaxation_analysis`.

Estimate the local field
------------------------

Below its Néel temperature of 37.85 K, CoF₂'s ordered Co moments give the
muon a static dipolar field. Define the order, then calculate the field at the
pinned site.

1. Select ``Magnetic Fields`` and click ``Magnetic structures…`` in the page
   header.
2. In the ``Magnetic structure manager``, enter a ``Name`` (such as
   ``CoF2 AFM``), use ``Add component…`` to add one collinear q = (0, 0, 0)
   component on the corner Co with 2.64 μB along ``+c`` and one on the
   body-centre Co with 2.64 μB along ``−c``, then click ``Save`` and ``Close``.

   .. figure:: ../_generated/screenshots/cof2_magnetic_structure_builder.webp
      :alt: The Magnetic structure manager with two collinear components, Co
            corner (2.64 μB along +c) and Co body centre (2.64 μB along −c),
            and the 3D cell preview with antiparallel moments.

      The antiferromagnet as two collinear components.

3. Click ``Add sites…`` to open the ``Site catalogue``, choose the lowest-energy
   pinned site (the 4c cluster), and add it to the ``Field Calculations`` table.

   .. figure:: ../_generated/screenshots/magnetic_muon_site_dialog.webp
      :alt: The Site catalogue opened from Magnetic Fields listing the pinned
            CoF2 stopping sites available to add as calculation rows.

      Adding the pinned 4c site from the Site catalogue.

4. In the new row's ``Magnetic structure`` column, select ``CoF2 AFM``, and
   leave ``Sample`` at ``None`` (the antiferromagnet has no net moment). Click
   ``Configure…`` on the row, tick ``Correct local field for muon-induced
   displacements``, and click ``OK``.
5. Click ``Calculate all`` in ``Run Calculations`` (or select the row and click
   ``Calculate selected``).

.. figure:: ../_generated/screenshots/cof2_magnetic_fields_page.webp
   :alt: The Magnetic Fields page for CoF2 showing the 4c site calculation row
         with its assigned antiferromagnetic structure and 0.1996 T result.

   The distortion-corrected 4c calculation row on ``Magnetic Fields``: 0.27 T
   from the rigid lattice, 0.20 T with the distortion correction.

The ``Field Calculations`` table reports the ``|B| (T)`` result inline, and
clicking ``Open results`` (or double-clicking the row) opens the results window
with the dipolar, Lorentz, contact, demagnetizing and distortion-correction
terms. :doc:`/user_guide/examples/cof2` compares both numbers with the MuFinder
paper and with experiment. These calculations use the optional ``muesr`` and
``muLFC`` backends.

For CoF₂ above T_N the field comes from the nuclear dipoles instead: right-click
the row and choose ``Nuclear widths…`` (or open it from the results window),
choose ``Zero field`` and ``Polycrystal``, and click ``Calculate`` for the width
``σ (μs⁻¹)``.

.. figure:: ../_generated/screenshots/nuclear_relaxation_dialog.webp
   :alt: The Nuclear Relaxation dialog with a zero-field polycrystal result of
         sigma 1.49 per microsecond at the distortion-corrected 4c site.

   The zero-field polycrystal width at the 4c site.

See :doc:`/user_guide/magnetic_fields`, and
:doc:`/user_guide/magnetic_fields_theory` for the physics.

Where to go next
----------------

- :doc:`/user_guide/examples/cof2` continues this project to the muon's
  zero-point motion and a hop between 4c sites, and compares each number with
  the literature.
- :doc:`/user_guide/quantum_corrections` estimates the muon's zero-point
  energy at each site you add to it from Gamma-point phonon calculations;
  :doc:`/user_guide/examples/alpha_n2` shows its analysis window.
- :doc:`/user_guide/energy_barriers` builds climbing-image NEB calculations
  between two relaxed sites; :doc:`/user_guide/examples/gdru2si2` runs one on
  real CASTEP outputs.
- :doc:`/user_guide/examples/fe` and :doc:`/user_guide/examples/mnsi` work the
  Magnetic Fields page on a ferromagnet and an incommensurate helix.
- :doc:`/user_guide/journal` records what you did in this project, day by day.
- :doc:`/user_guide/overview` lists everything else each stage can do.
