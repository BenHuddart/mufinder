K-point Spacing Convention
==========================

CASTEP accepts a Monkhorst-Pack sampling either as an explicit
``KPOINT_MP_GRID`` or as a ``KPOINT_MP_SPACING`` in Å⁻¹ from which it derives
the grid. MuFinder converts in both directions in
``mufinder.science.kpoint_grids``. A suggested spacing must reproduce the
grid on its reference cell at the precision available in the input file
and the parameter editor.

Throughout, ``|b_i|`` is the length of reciprocal lattice vector ``i``
including the factor of 2π, ``s`` is a spacing in Å⁻¹ and ``N_i`` is the grid
count along axis ``i``.

Spacing to grid
---------------

MuFinder models CASTEP's spacing rule as

.. code-block:: text

   N_i = floor( |b_i| / (2π · s) ) + 1

``grid_from_spacing(lattice_vectors, spacing)`` allows four units in the
last place of the ratio for floating-point roundoff at an integer. The
initial SCF k-point estimate uses this rule on the actual input text.
A non-positive or non-finite spacing raises ``ValueError``.

For example, in CASTEP 26.11 dry runs on a cubic 5.43 Å cell with Si at
(0, 0, 0) and (¼, ¼, ¼), PBE, 300 eV and no symmetry generation,
0.0460405156537 Å⁻¹ gave a 5×5×5 grid with 63 reduced points.
0.0460405156538 Å⁻¹ gave 4×4×4 with 32. On a cubic 5 Å cell the
exact breakpoint 0.05 Å⁻¹ gave 5×5×5.

The formula is piecewise constant in ``s``. Axis ``i`` changes its count only at
the breakpoints ``s = |b_i| / (2π · n)`` for integer ``n``, so the formula gives
a grid ``(N_1, N_2, N_3)`` exactly for every spacing in the half-open range

.. code-block:: text

   ( max_i |b_i| / (2π · N_i),  min_i |b_i| / (2π · (N_i − 1)) ]

where an axis with ``N_i = 1`` contributes nothing to the upper bound. The
exclusive lower bound is the grid's physical k-point spacing; a value at that
bound gives one more k-point on the axis that attains it.

Grid to spacing
---------------

The mathematical upper bound can round up across a breakpoint.
``spacing_from_grid(lattice_vectors, grid)`` therefore intersects the bounds
for the original cell with those for the Cartesian lattice vectors written
to the ``.cell`` file. The writer uses 12 significant figures for both
the vectors and the spacing. The parameter editor uses 12 decimal places.

MuFinder rounds down to the coarsest value inside this intersection at
the available precision. It leaves a margin of eight units in the last
place at each end to avoid floating-point ambiguity. With ``compact=True``,
it starts at four significant figures and adds digits until a value fits.
For example, on the 5.43 Å cell the 5×5×5 grid has an editor suggestion
of 0.046040515653 Å⁻¹ and a compact label of 0.04604 Å⁻¹.

A non-positive grid count, empty intersection or lack of a representable
interior value raises ``ValueError``. Gamma-only sampling also raises
``ValueError`` because it has no finite upper bound. These checks apply
to suggestions. User-supplied values follow the ordinary writer formatting.

``kpoint_count_for_spacing(lattice_vectors, spacing)`` omits the ``floor`` to
place spacing ticks on the k-point count axis. Its continuous value,
``∏_i (|b_i| / (2π · s) + 1)``, equals the grid count only when all three
ratios ``|b_i| / (2π · s)`` are integers. For example, on a 4×6×8 Å
orthorhombic cell at 0.125 Å⁻¹, the tick lies at 14 while the 3×2×2 grid
has 12 points.

Sweep grids
-----------

``generate_kpoint_grids(lattice_vectors, spacing)`` builds the k-point
convergence sweep. It probes ``grid_from_spacing`` at every breakpoint
``|b_i| / (2π · n)`` from coarse to fine, clamps each result to the grid of the
target spacing, and returns each distinct grid once, from ``(1, 1, 1)`` up to
that cap. Each axis therefore steps independently, following CASTEP's own
spacing curve; for a cubic cell the sweep is the isotropic ramp ``(1, 1, 1)``,
``(2, 2, 2)``, ….

Sweep jobs use explicit grids. In an anisotropic cell, two breakpoints
can be so close that even a generated grid has no safe decimal spacing.
A hand-entered grid can also fall outside the spacing curve entirely.
Both remain usable as explicit grids.

Where spacings appear
---------------------

- **Convergence examiner results.** The per-quantity results and the
  recommendation use the same compact spacing for each grid on the swept
  cell (see :doc:`/user_guide/convergence_criteria`). Only grids with a safe
  suggestion receive a spacing. The series decreases strictly. Reopening
  an analysis refreshes the displayed spacings from the current grids and
  lattice without rerunning the analysis or rewriting the saved results.
- **Overview snapshots.** The adopted k-point snapshot stored in the project
  carries per-point spacings. Before the overview displays it, the spacings are
  recomputed from the cell the sweep ran on (the host when the snapshot does
  not record one), so the display always follows the current formula. The
  stored snapshot is not rewritten.
- **Examiner spacing axis.** The secondary axis carries round spacing values
  placed with ``kpoint_count_for_spacing``, not per-grid spacings.
- **Configure-dialog defaults.** In the pristine relaxation, muon relaxation
  and UEP configure dialogs, rows set by grid or an explicit k-point list have
  their inactive spacing editor seeded from the project grid and its reference
  lattice through ``spacing_from_grid`` (and rows set by spacing or an explicit
  k-point list have their inactive grid editor seeded from the rescaled project
  grid when every selected row shares the same default grid), so switching the
  k-point choice starts from a value that reproduces the project grid. A
  grid with no representable suggestion, one with no reference lattice,
  or a read-only row seeds no spacing.

Supercells
----------

The suggestion applies to the reference lattice. Supercell grids come from
``equivalent_grid_for_supercell(reference_lattice, reference_grid,
supercell_lattice)``, which scales each axis count by
``|b_i(supercell)| / |b_i(reference)|`` and rounds up, so the supercell is never
sampled more coarsely than the reference grid.

Key modules
-----------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Module
     - Role
   * - ``mufinder.science.kpoint_grids``
     - ``grid_from_spacing``, ``spacing_from_grid``, ``generate_kpoint_grids``,
       ``kpoint_count_for_spacing``, ``equivalent_grid_for_supercell``.
   * - ``mufinder.app.convergence_examiner``
     - Per-grid spacing labels, snapshot spacing recomputation and the
       spacing axis ticks.
   * - ``mufinder.app.workflow_table_utils``, ``mufinder.app.workflow_row_widget``
     - ``SupercellColumn.suggested_spacing`` and the spacing default in the
       configure dialogs.
   * - ``mufinder.app.kpoint_convergence_widget``
     - ``Generate from spacing…`` rows of the k-point sweep, through
       ``generate_kpoint_grids``.
   * - ``tests/science/test_kpoint_grids.py``
     - The round-trip, sweep and floating-point cases above, including
       hexagonal AlF\ :sub:`3` and cubic LiF checks.

Irreducible k-points
--------------------

``irreducible_kpoint_count(grid, rotations, time_reversal=True)`` counts the
symmetry-distinct points of a Monkhorst-Pack grid. The grid has the points
``k_i = (2r − q_i − 1) / (2 q_i)`` for ``r = 1 … q_i``, so an even ``q_i`` leaves
Gamma out. Two points are the same when an operation of the group the
rotations generate, with time reversal (``k → −k``), maps one onto the other
modulo a reciprocal lattice vector; an image that falls between grid points
still belongs to its orbit. The rotations are spglib's fractional real-space
matrices and act on ``k`` through their transpose. The arithmetic is exact, on
integers over the common denominator ``2 · lcm(q_1, q_2, q_3)``. These rules
reproduced the ``Number of kpoints used`` of CASTEP dry runs of synthetic cells
in every case tested; ``mufinder.services.kpoint_parallelism`` resolves a job's
inputs into this count.
