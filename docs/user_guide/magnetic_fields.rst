Magnetic Fields
===============

The ``Magnetic Fields`` workflow builds magnetic structures, calculates local
fields at candidate muon stopping sites, and simulates μSR polarisation spectra
across two tabs: ``Local fields`` and ``Polarisation``. Use ``Local fields`` to
define the magnetic order of the host, pick a muon site, and read off the
dipolar, Lorentz, contact and demagnetising fields there, and ``Polarisation``
(:doc:`polarisation`) to simulate :math:`P(t)` and its Fourier spectrum from
completed rows. The physics behind the numbers, with worked examples, is on
:doc:`/user_guide/magnetic_fields_theory`.

Before you start
----------------

- Load a host structure. Without one, the editing and calculation controls on
  the page are disabled.
- To calculate fields at candidate sites from your project, finish a UEP batch
  search or structural-relaxation clustering first so those sites appear in the
  Site catalogue (see `Choose muon sites`_). You can also add manual fractional
  positions directly.
- Define at least one magnetic structure in ``Magnetic structures…`` (or import
  an ``.mcif`` file or enter spins on :doc:`/user_guide/host_structure` and
  convert them in the builder).
- Field calculations use the optional ``muesr`` and ``muLFC`` backends (see
  `Dependency handling`_).
- A row is ready to run once its muon site is valid (at least 0.5 Å from every
  host atom) and it has an assigned magnetic structure with at least one enabled
  component.

Calculate fields
----------------

.. figure:: ../_generated/screenshots/fe_magnetic_fields_page.webp
   :alt: The Magnetic Fields page for bcc iron showing the Field calculations
         table with octahedral and tetrahedral calculation rows, their assigned
         magnetic structure and sample, status, and inline |B| (T) summary.

   bcc iron (:doc:`/user_guide/examples/fe`) on the ``Magnetic Fields`` page:
   each row pairs a muon site with a saved magnetic structure and optional
   sample, and reports its grouped ``|B| (T)`` summary inline.

All local-field calculations for the active host live in the unified
``Field calculations`` table (``Label``, ``Site``, ``Magnetic structure``,
``Sample``, ``Status``, ``|B| (T)``, ``Parameters``, and a per-row remove
button). A typical pass through the page is:

1. Click ``Magnetic structures…`` in the page header to open the magnetic
   structure manager and build or import one or more named magnetic models for
   the host (see `Define magnetic structures`_). Optionally click ``Samples…``
   to create reusable demagnetising sample geometries (see `Set the
   demagnetising field`_).
2. Add calculation rows to the ``Field calculations`` table:

   - Click ``Add sites…`` to pick one or more sites from the shared Site
     catalogue (relaxed sites and unrelaxed UEP estimates are both available,
     and the same site can be added multiple times to compare different magnetic
     structures, samples, or contact couplings).
   - Click ``Add manual site…`` to enter a custom fractional coordinate
     ``(fx, fy, fz)`` in the host cell.
   - Double-click a row's ``Label`` cell to rename it in place.

3. Assign a ``Magnetic structure`` and optional ``Sample`` (``None`` by default)
   directly from each row's combo box. Hover over a shortened selection to
   see its full name. Selecting multiple rows first lets you
   assign a structure or sample to all selected rows at once, and choosing
   ``Manage magnetic structures…`` or ``Manage samples…`` opens the manager in
   select mode to pick or create an asset for the targeted rows.
4. Optionally click ``Configure…`` on a row (or ``Configure selected
   parameters…`` for multiple rows) to adjust equivalent-site expansion
   (``Include equivalent sites``, ticked by default), muon-induced distortion
   correction (for relaxed sites), hyperfine contact coupling (with
   ``Fill from Hyperfine Coupling…`` when a matching result exists), contact
   shell ``nnn`` and ``rcont``, or measured bulk magnetisation (see `Set the
   calculation parameters`_).
5. Click ``Calculate all`` in the ``Run calculations`` card (or select specific
   rows and click ``Calculate selected``). Calculations run off the GUI thread
   with a progress dialog whose ``Cancel`` stops after confirmation and keeps
   any rows already completed.
6. Read the inline ``|B| (T)`` summary in the table and click ``Open results``
   (or double-click a completed row) to open its non-modal results window:

   - Commensurate rows group symmetry-equivalent images whose ``|B|`` matches
     within ``0.25 mT``, showing ``0.5421 (×4)`` for a single group, both
     groups when two distinct fields appear, or a range with group count when
     three or more groups appear (with the full breakdown in the cell tooltip
     and results window). An order with ``q ≠ 0`` lists one entry per
     translation with a distinct phase up to period 12 (see :ref:`What a
     commensurate result lists <magnetic-fields-translations>`).
   - Incommensurate rows show ``mean (min–max)`` in ``|B| (T)``. Opening the
     results window shows the mean and RMS magnitude of each field term over
     sampled phases, convergence checks, and the embedded ``p(|B|)``
     distribution plot. ``Export data…`` saves whitespace-separated columns
     under ``#`` header lines (project name, source jobs, timestamp, site
     positions, calculation settings, ``# Columns:`` and ``# Units:``) that
     ``numpy.loadtxt`` reads directly.
   - A warning marker ``⚠`` beside ``|B| (T)`` indicates a contact-shell tie
     warning, a convergence check needing attention, an unrelaxed UEP site
     estimate, or a result from an older calculation method; hover the cell or
     open the results window for details.
   - Editing any input on a completed row marks its status ``edited`` while
     preserving the previous result until you recalculate. Failed rows show
     ``failed``; double-click or choose ``Inspect failure`` from the row
     context menu to read the full error.

   .. figure:: ../_generated/screenshots/mnsi_distribution_breakdown.webp
      :alt: The Magnetic Fields results window for the MnSi helix distribution
            at site II showing mean and RMS field terms, convergence checks,
            and the p(|B|) distribution plot.

      The results window for the helix in :doc:`/user_guide/examples/mnsi` at
      site II. Every term averages to zero over the phase of the helix; the
      RMS column shows that the contact term is the largest.

7. Optionally open ``Dipolar tensor…`` or ``Nuclear widths…`` from the row
   context menu or from the footer of the row's results window (see `Calculate
   a dipolar tensor`_ and `Calculate nuclear relaxation`_).
8. To simulate the muon-spin polarisation from your calculated fields, click
   ``Simulate polarisation…``. It opens the three-stage configuration dialog
   pre-filled with the selected completed rows (or all completed rows when none
   are selected), runs the simulation, switches to the ``Polarisation`` tab
   (:doc:`polarisation`), and opens its non-modal results window.

Commensurate magnetic structures — those whose wavevectors have a period of 12
or less and give at most 512 phase sets — produce discrete vector field
results. Incommensurate structures, including longer-period fractions such as
``q = (0.22, 0, 0)``, produce sampled field-distribution summaries. Missing
``muesr``/``muLFC`` backends are reported when a calculation runs rather than
at startup.

Each completed field calculation records a ``Magnetic field calculated`` entry
in the :doc:`/user_guide/journal`.

Define magnetic structures
--------------------------

MuFinder stores named magnetic structures per host in the project's
``Magnetic structures…`` manager (``Magnetic structure manager``). Each
magnetic structure is a set of Fourier components with propagation vectors
applied to chosen atoms (see :doc:`/user_guide/magnetic_fields_theory`). The left pane lists the host's saved structures (name, magnetic order and
calculation-row usage, with component counts in the order tooltip) with
``New``, ``Duplicate``, ``Delete`` and ``From host spins``; the right pane
edits the active draft's ``Name``, components, propagation-vector basis and 3D
spin preview.

When a host has spins set on :doc:`/user_guide/host_structure` or moments
imported from an ``.mcif`` file (see `Import a structure from an MCIF file`_),
click ``From host spins`` in the saved-structures pane to convert them into a
saved magnetic structure in one step. When the host has no magnetic moments,
``From host spins`` is disabled. Later spin or propagation-vector edits on
``Host Structure`` leave saved magnetic structures untouched.

.. figure:: ../_generated/screenshots/cof2_magnetic_structure_builder.webp
   :alt: The Magnetic structure manager with two collinear q = 0 components on
         the two Co atoms of CoF2, with moments of 2.64 μB along +c and −c,
         and the 3D spin preview below.

   The collinear antiferromagnet of :doc:`/user_guide/examples/cof2` in the
   ``Magnetic structure manager`` as one component per Co sublattice.

Import a structure from an MCIF file
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To start from a magnetic CIF, import the ``.mcif`` file as the host structure
(see :doc:`/user_guide/host_structure` for the import itself), then open the
builder. MuFinder imports magnetic metadata from ``.mcif`` files before any
field or spectral calculation is attempted:

- the magnetic symmetry operations and centerings are applied to the listed
  sites, so the host holds every atom of the magnetic cell and every image of a
  magnetic site carries its moment, reversed where the operation includes time
  reversal (see :doc:`/user_guide/host_structure`);
- atom labels from ``_atom_site_label`` are preserved so magnetic-site labels
  can be mapped back to concrete unit-cell atom indices; each generated atom
  keeps the label of the site it was generated from;
- propagation vectors are read from both legacy scalar tags such as
  ``_cell_wave_vector_x/y/z`` and MCIF triplet entries such as
  ``_magnetic_propagation_vector_kxkykz``;
- multiple imported propagation vectors are mapped onto the model's first three
  propagation-vector basis rows;
- atom-site moments are read from dotted and underscored
  ``_atom_site_moment`` dialects, including fraction and uncertainty notation
  in numeric fields, and converted to Cartesian vectors in μB:
  ``crystalaxis`` components lie along the unit lattice directions,
  ``m = Σ m_i a_i/|a_i|``, and ``cartn`` components are already Cartesian;
- moment labels are matched by exact atom label first, then by a unique
  ``label_...`` atom-label expansion.

When an MCIF-derived host is converted into a MuFinder magnetic model, each
atom with a moment becomes an atom-targeted component, whose metadata records
the coordinate system the file gave its components in. For finite propagation
vectors MuFinder stores a complex Fourier coefficient
``S(q) = m exp(2 pi i q.r_i)`` for atom ``i`` so that the model's evaluation
formula (see :doc:`/user_guide/magnetic_fields_theory`) reconstructs the real
MCIF unit-cell moment ``m`` at ``cell_offset=(0, 0, 0)``. MuFinder does not
import or simulate spectra from MCIF files.

Build components in the manager
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/mnsi_magnetic_structure_builder.webp
   :alt: The Magnetic structure manager showing the left-handed MnSi helix
         component on Element: Mn, the compact Propagation vectors strip with
         Edit q basis…, and a 2 × 2 × 2 3D spin preview below.

   The helix of :doc:`/user_guide/examples/mnsi`, a 0.385 μB left-handed Mn
   helix about q = (0.0147, 0.0147, 0.0147), previewed over ``2×2×2`` cells.
   The structure type is ``incommensurate``.

The right pane of ``Magnetic structure manager`` holds the component toolbar,
the component table, a compact ``Propagation vectors:`` strip when any
component uses a finite propagation vector, and the live 3D structure viewer
with ``Preview cells (a × b × c)`` boxes in its control row. The component
table lists ``Enabled``, ``Component``, ``Type``, ``Apply to``, ``q`` and
``Moment`` for each component. ``Apply to`` and ``Moment`` show concise
human-readable summaries (for example ``Atom 1 (Co)``, ``Element: Mn``,
``2.64 μB along +c`` or ``0.385 μB, left-handed``); hover either cell for the
full fractional coordinates, atom list, complex Fourier vectors and phases.
The ``q`` column gives each distinct wavevector a component uses as its q-basis
combination and its value in reciprocal lattice units, for example
``q1 = (0.25, 0, 0)`` or ``q1 − q2 = (0.25, -0.25, 0)``; a q = 0 term shows the
vector alone.

To build and save a structure:

1. Click ``Magnetic structures…`` in the page header, then select an existing
   saved structure or click ``New`` to start a fresh draft and enter a
   ``Name``. (For a host that already carries spins or MCIF moments,
   ``From host spins`` in the left pane creates and saves a structure directly
   with ``Type`` set to ``Moment``.)
2. Add components from the toolbar:

   - ``Add component…`` opens ``Add magnetic component`` to create a collinear,
     spin-density-wave, helix, cycloid or conical component from crystal axes
     or a custom Cartesian vector, with a propagation vector along a reciprocal
     axis (in ``r.l.u.`` or ``Å⁻¹``), as a typed vector, or from the stored
     basis rows (see `Configure a magnetic component`_ and `Set the propagation
     vectors`_).
   - ``Add texture…`` creates one grouped multi-q texture assignment,
     supporting square and hexagonal skyrmion lattices as well as custom
     Fourier texture terms (see `Add a multi-q texture`_).

   Components can be applied to all atoms, to atoms of an element, to a
   symmetry-equivalent site, or to atoms selected in the preview via the
   ``Apply to`` combo box. Adding the component clears that selection.

3. Adjust the table:

   - ``Edit…`` (or double-clicking any cell outside ``Enabled`` and
     ``Component``) reopens the selected component in ``Edit magnetic
     component`` (or the texture dialog) so its type, target, moment,
     direction, propagation vector, phase and label can be changed, including
     its :ref:`per-atom phases <magnetic-fields-per-atom-phases>`.
     Double-clicking the ``Component`` cell renames a component in place.
   - ``Duplicate`` inserts a copy of each selected component directly below its
     original. A copy keeps the original's target, Fourier terms, phases,
     enabled state and texture settings, shares its q-basis slots, and gets a
     ``(copy)`` label suffix; the copies are selected afterwards.
   - ``Remove`` deletes the selected components after a confirmation whose
     default answer keeps them; ``Delete`` and ``Backspace`` do the same.
   - Untick the ``Enabled`` checkbox to switch a component off without deleting
     it. A disabled component keeps its row, shown in muted text, and is saved
     with the model, but it is left out of the preview, the structure type, the
     magnetic-ion defaults of the dipolar tensor dialog and every field
     calculation. Editing a component keeps its enabled state. When every
     component is disabled the preview and structure type are empty.

4. Check the preview:

   - Selecting no rows previews the full magnetic structure. Selecting one or
     more rows previews only those components and shows a bar beneath the
     table; click ``Show all`` (or empty space in the table) to clear the
     selection and return to the full preview. When every selected component is
     disabled the preview shows no moments and says so.
   - The ``Preview cells (a × b × c)`` boxes in the viewer's control row
     evaluate the magnetic moments outside the unit cell so longer-wavelength
     propagation vectors can be inspected.

5. Save and use the structure:

   - On a new draft, click ``Save`` to store it under ``Name`` (``Save as`` is
     disabled until the new structure is saved once).
   - On a saved structure with unsaved edits, ``Save`` updates it in place
     (confirming first if completed calculation rows will become ``edited`` or
     ``incomplete``), while ``Save as`` writes a separate copy leaving the
     original unchanged. When there are no unsaved changes, ``Save`` is
     disabled and ``Save as`` creates a copy.
   - When the manager was opened in select mode from a calculation row's
     ``Magnetic structure`` combo box, click ``Use selected`` once the chosen
     structure is saved and clean.

Set the propagation vectors
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every Fourier term stores its wavevector as a combination of the model's three
q-basis rows, ``q = l q1 + m q2 + n q3``. When every component has ``q = 0``,
no propagation-vector controls are shown. As soon as any component references a
basis row, a compact ``Propagation vectors:`` strip appears beneath the
component table listing the active rows (for example
``Propagation vectors: q1 = (0.0147, 0.0147, 0.0147)``; hover it to see which
components use each row) with an ``Edit q basis…`` button on the right.

Clicking ``Edit q basis…`` opens ``Edit propagation-vector basis``, which shows
all three stored basis rows:

- ``Row`` names the row, ``q1`` to ``q3``;
- ``q (r.l.u.)`` is the stored vector ``h, k, l``;
- ``Used by`` lists, in table order, every component with a term that
  references the row, marking disabled components ``(disabled)``, or says
  ``Unused``.

A vector for a first component is entered in the dialog that adds it, so
nothing has to be typed into the basis beforehand.

.. figure:: ../_generated/screenshots/mnsi_q_basis.webp
   :alt: The Edit propagation-vector basis dialog with row q1 holding 0.0147,
         0.0147, 0.0147 used by the MnSi helix, and q2 and q3 unused.

   ``Edit propagation-vector basis`` for the helix of
   :doc:`/user_guide/examples/mnsi`: ``q1`` holds the helix wavevector while
   ``q2`` and ``q3`` are unused.

To choose a component's q, click ``Add component…`` (or ``Edit…``). The
component dialog's ``Propagation`` choice sets how the component's q is defined
and stored:

- ``None (q = 0)`` (available for ``Collinear`` components) sets a uniform
  q = 0 moment that uses no basis row;
- ``Along a*``, ``Along b*`` or ``Along c*`` enters a signed scalar wavevector
  along that reciprocal axis in ``r.l.u.`` or ``Å⁻¹`` and assigns a basis row
  automatically;
- ``Enter a vector (r.l.u.)`` takes a typed ``q (r.l.u.)`` vector and assigns a
  row automatically: the vector reuses a row that already holds it, and
  otherwise fills a row that no other component uses. When every row is in use
  by other components, the builder refuses the new wavevector with a
  ``No q-basis slot available`` warning;
- ``qN = (h, k, l)``, offered for each row that holds a non-zero vector, stores
  the component on that row;
- ``Combination of basis rows`` shows ``Basis coefficients`` for ``q1``,
  ``q2`` and ``q3`` (rows without a vector stay disabled) and a live expression
  beneath them such as ``q = q1 − q2 = (-0.5, 0, 0.25)``, storing the component
  as that combination.

.. figure:: ../_generated/screenshots/mnsi_q_picker.webp
   :alt: The Edit magnetic component dialog for a left-handed helix, with
         Reference direction set to Crystal axis a and Propagation set to
         q1 = (0.0147, 0.0147, 0.0147).

   ``Edit…`` on the helix reopens it with ``Reference direction`` restored to
   ``Crystal axis a`` and ``Propagation`` set to ``q1 = (0.0147, 0.0147,
   0.0147)``, so the component follows the row if the row is edited.

A combination with no coefficient, one that uses a row without a vector, or one
that sums to q = 0 is refused when the dialog is accepted. A component stored on
rows follows them when a row is edited. ``Edit…`` reopens a component on ``None
(q = 0)`` when q = 0, on the stored basis row or combination it references, or
on ``Enter a vector (r.l.u.)`` otherwise.

To change a stored row directly, click ``Edit q basis…`` and double-click its
``q (r.l.u.)`` cell. The entry is three numbers separated by commas or spaces,
optionally in brackets. Clicking ``OK`` applies the edited basis: components
keep their basis coefficients, so every component that uses the row changes
wavevector with it, and the ``q`` column, ``Propagation vectors:`` strip,
preview and structure type update at once. An edit is refused with a warning,
and the row keeps its vector, when:

- the entry is not three numbers;
- the row is used by a texture. A texture's moment directions are built from
  its q vectors, so the cell is read-only; edit the texture instead;
- the row is used by a helix, cycloid or conical component and the edit would
  turn any of that component's wavevectors. Those moment planes and cone axes
  are built around the q direction, so only the wavelength can change here: a
  component on a single row accepts any positive multiple of that row, and a
  component that combines rows, such as ``q1 + q2``, refuses any change to
  either of them;
- the row is used by a component and the new vector is zero;
- another row already holds the same vector.

An unused row accepts any vector. The edited basis is stored with the magnetic
structure when you click ``Save`` (or ``Save as``) in the manager.

.. _magnetic-fields-per-atom-phases:

Set per-atom phases
~~~~~~~~~~~~~~~~~~~

A component's ``Phase (turns)`` shifts every atom it applies to. A per-atom
phase is an extra phase in turns for one atom alone, added to the component's
phase and to the :math:`\mathbf{q} \cdot \mathbf{r}` phase of the atom's
position, so a sublattice phase needs one component rather than one per atom.
Half a turn reverses an atom's moment in a q = 0 component.

Next to ``Phase (turns)`` in the component dialog, ``Per-atom phases…`` opens a
table of the targeted atoms: number, species, fractional position and an
editable ``Extra phase (turns)`` cell, blank for 0. When any targeted atom has a
non-zero phase, a summary line (``Per-atom: …``) appears beneath the phase row.
A phase must lie between -10 and 10 turns; any other entry is refused with a
warning that names the atom when ``OK`` is clicked. ``Clear phases`` blanks
every cell after a confirmation. ``Cancel`` leaves the phases as they were.

The table lists only the atoms the current ``Apply to`` choice selects, and the
component keeps only their phases. While the dialog is open, the phase of an
atom the target drops is remembered and comes back if the target covers it
again.

.. figure:: ../_generated/screenshots/cof2_atom_phases.webp
   :alt: The Per-Atom Phases dialog for a component on both Co atoms of CoF2,
         with an extra phase of 0.5 turns on the body-centre Co, atom 2.

   The CoF₂ antiferromagnet as one q = 0 component on both Co: half a turn on
   the body-centre Co reverses its moment.

Configure a magnetic component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Add component…`` opens ``Add magnetic component`` (and ``Edit…`` or
double-clicking a component row reopens an existing component as ``Edit
magnetic component``). The dialog adapts its controls to the chosen component
type:

1. ``Type``: ``Collinear``, ``Spin-density wave``, ``Helix``, ``Cycloid`` or
   ``Conical``. The ``?`` button beside it explains the Fourier-coefficient and
   real-space form for the current choices.
2. ``Apply to``: ``All atoms``, an element (``Element: Co``), a
   symmetry-equivalent site, or the atoms selected in the preview.
3. ``Moment`` in ``μB`` (non-negative for ``Collinear``; positive for modulated
   types).
4. ``Direction`` (for ``Collinear`` and ``Spin-density wave``) or ``Reference
   direction`` (for ``Helix``, ``Cycloid`` and ``Conical``): ``Along +a`` to
   ``Along −c`` for collinear components, ``Crystal axis a`` to ``Crystal axis
   c`` for modulated components, or ``Custom vector (x, y, z)``, which reveals
   Cartesian ``Vector (x, y, z)`` fields. For rotating types the reference axis
   defaults to the crystal axis most nearly perpendicular to q, preferring a,
   then b, then c, and resets to that default when ``Propagation`` changes, but
   not when only δ changes. A typed q follows the default until a direction is
   chosen, and then keeps that direction; if q ends up parallel to it, the
   summary line says so. For a helix and a conical structure the rotation plane
   is perpendicular to q and the moment at zero phase lies along the reference
   direction projected into that plane; a conical structure's cone axis is q.
   For a cycloid the rotation plane holds q and the reference direction. For a
   spin-density wave the moment is modulated along the chosen direction.
5. ``Propagation``: ``None (q = 0)`` (the default for ``Collinear``), ``Along
   a*``, ``Along b*`` or ``Along c*`` with a scalar wavevector (default ``Along
   c*`` with δ = 0.25 r.l.u. for modulated types), ``Enter a vector (r.l.u.)``
   with a typed ``q (r.l.u.)`` for any other direction, or a stored basis row
   ``qN`` or ``Combination of basis rows``. The unit beside the scalar
   wavevector is ``r.l.u.`` (``Wavevector δ (r.l.u.)``) or ``Å⁻¹``
   (``Wavevector k (Å⁻¹)``), the signed length of the wavevector along the
   chosen axis, :math:`2\pi` included. It is converted through the lattice,
   :math:`q_i = \mathbf{k} \cdot \mathbf{a}_i / 2\pi`, and the summary line
   shows the resulting q in r.l.u. δ lies between -4 and 4 r.l.u., and k
   between the same wavevectors in Å⁻¹, :math:`\pm 4 |\mathbf{a}^*|` along
   ``a*`` (likewise ``b*`` and ``c*``), so switching the unit converts the typed
   value and q stays the same.
6. ``Handedness`` (for ``Helix``, ``Cycloid`` and ``Conical``) and ``Cone angle
   (degrees)`` (for ``Conical`` only).
7. ``Phase (turns)`` with ``Per-atom phases…``, and a ``Label`` that follows the
   choices, such as ``Collinear Co along +c`` or ``Helix along c*``, until it is
   edited.

.. figure:: ../_generated/screenshots/mnsi_preset_helper.webp
   :alt: The Add magnetic component dialog set to a left-handed helix with the
         typed vector q = (0.0147, 0.0147, 0.0147), Reference direction Crystal
         axis a, moment 0.385 μB and Apply to set to Element: Mn.

   The helix of :doc:`/user_guide/examples/mnsi`. Its q has no crystal-axis
   choice, so it is entered with ``Enter a vector (r.l.u.)``.

A live summary beneath the form describes the geometry the choices give. Only a
conical component reads the cone angle, so a hidden, invalid cone angle never
blocks another type. A reference direction parallel to q, a zero modulated
wavevector, an unresolved atom target or a non-positive modulated moment is
reported there and refused when the dialog is accepted. When ``Edit…`` reopens
a component whose stored direction matches a crystal axis (or its projection
perpendicular to q for a rotating type), that axis choice is restored
automatically; off-axis directions reopen under ``Custom vector (x, y, z)``.

Add a multi-q texture
~~~~~~~~~~~~~~~~~~~~~

To add a skyrmion lattice or another multi-q texture, choose ``Multi-q
texture…`` in the builder's ``Add`` menu. The ``Add magnetic texture`` dialog starts from an abstract spin
texture before applying it to selected atoms:

1. In the ``Texture`` group, choose the ``Texture type`` (``Hexagonal
   skyrmion``, ``Square skyrmion`` or ``Custom Fourier texture``), choose what
   the texture applies to in ``Apply to`` (``All atoms``, ``Element``,
   ``Equivalent site`` or ``Selected atoms``), and enter a ``Label`` and the
   ``Amplitude`` (in μB). An equivalent site's label names every atom in it;
   when it is too long for the box it ends in an ellipsis, and its tooltip and
   the list show it whole.
2. Set the ``Propagation basis`` and, for a skyrmion, the ``Skyrmion
   parameters`` (``Core direction``, ``Rotation`` — ``Bloch`` or ``Néel``,
   ``Helicity``, ``Cone angle (°)`` and, for a square skyrmion,
   ``Background``). A custom texture takes its terms from the ``Custom Fourier
   terms`` table, where ``Add Fourier term`` adds a row and ``Remove selected``
   (or Delete/Backspace) removes selected rows after confirmation.
3. Optionally normalise and prune the texture in ``Magnitude and pruning``
   (see `Normalise a texture`_).
4. Check the ``Spin texture preview`` and accept the dialog. ``Edit…`` reopens
   a saved texture in the ``Edit magnetic texture`` dialog.

The dialog's 2D preview shows the abstract texture in reduced phase
coordinates as a repeated quiver plot: arrow direction shows the in-plane
moment component and arrow colour shows the out-of-plane moment component,
making skyrmion cores and helicity visible before the texture is applied to
atoms. If the texture has no out-of-plane component, the colour scale falls
back to moment magnitude. The main builder's 3D viewer then previews the
accepted texture on the actual host structure and selected supercell. The
preview canvas can be switched between light and dark modes without changing
the rest of the MuFinder interface; each canvas keeps its own colours in either
theme, and the structure-viewer backgrounds and axis triads follow the active
application palette (see :doc:`/user_guide/structure_viewer`).

Tick ``Show |m| map`` in the preview header to replace the arrows with a colour
map of the moment magnitude over one magnetic cell, with a colour bar in μB.
The map is sampled on the u–v plane of ``Grid (u, v, w)`` in the ``Magnitude
and pruning`` group, the grid the ``|m|`` statistics in the diagnostics use
(with ``w`` above 1 the statistics also cover the other planes), so it shows
where a texture needs normalising and how flat a normalised texture is. Its axes
are fractions of the magnetic cell vectors ``a₁`` and ``a₂`` (see below).

Check the topological charge
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The diagnostics under the preview report the ``Topological charge per magnetic
cell``: ±1 for a skyrmion lattice, 0 for a helix or a modulated ferromagnet.
The magnetic cell is spanned by the real-space vectors ``a₁`` and ``a₂`` dual
to the first two propagation vectors (``qᵢ · aⱼ = δᵢⱼ``). MuFinder samples the
moment direction :math:`\hat{\mathbf{n}} = \mathbf{m}/|\mathbf{m}|` on a
64 × 64 grid over that cell and sums the signed solid angle of every grid
triangle,

.. math::

   \tan\frac{\Omega}{2} =
   \frac{\hat{\mathbf{n}}_1\cdot(\hat{\mathbf{n}}_2\times\hat{\mathbf{n}}_3)}
   {1 + \hat{\mathbf{n}}_1\cdot\hat{\mathbf{n}}_2
      + \hat{\mathbf{n}}_2\cdot\hat{\mathbf{n}}_3
      + \hat{\mathbf{n}}_3\cdot\hat{\mathbf{n}}_1},
   \qquad Q = \frac{1}{4\pi}\sum\Omega,

which gives the right integer once the grid resolves the texture: more than
twice as many points along each cell vector as the highest Fourier frequency
along it, so that no term aliases, and neighbouring samples less than 90° apart.
Until both hold, the grid is doubled up to 256 × 256; beyond that the charge is
reported as undefined.

The sign is read looking down the normal of the texture plane oriented towards
+z (towards +y, then +x, when the plane contains z). A skyrmion whose core
points along −z in a +z background has :math:`Q = -1`, so the hexagonal preset
gives −1 with the default core direction (0, 0, −1) and +1 with the core along
+z; the helicity and the Bloch or Néel type do not change it. For the square
preset the background decides which way the cores point: a ``Background``
opposite the core direction gives the same sign as the hexagonal preset, one
along the core direction gives the opposite sign, and a background large enough
to stop the moments winding gives 0.

A custom texture may use a third propagation vector that lies in the plane of
the first two, such as ``k3 = −(k1 + k2)``; its terms are rewritten on ``k1``
and ``k2``. The charge is reported as undefined when ``|m|`` vanishes somewhere
in the cell, as it does for the square preset with zero background and for a
pure spin-density wave; when the texture uses a third propagation vector out of
that plane or is not periodic on the magnetic cell; and when even the finest
grid is too coarse.

The accepted texture appears as one component row so that editing, preview
selection, and atom targeting remain intuitive; ``Edit…`` reopens it in the
texture dialog.

How a texture is defined
^^^^^^^^^^^^^^^^^^^^^^^^

The texture builder follows the same formalism used internally by the
component builder. A texture is a sum of complex Fourier terms:

.. math::

   \mathbf{m}(\mathbf{r}) =
   \Re\left[\sum_j \mathbf{S}_j
   \exp\left(-2\pi i\,\mathbf{q}_j\cdot\mathbf{r}\right)\right].

Each texture term stores ``q=(l,m,n)`` in a local propagation basis:

.. math::

   \mathbf{q}_j = l_j\mathbf{k}_1 + m_j\mathbf{k}_2 + n_j\mathbf{k}_3.

When the texture is accepted, MuFinder maps those local basis vectors onto the
magnetic model's three stored propagation-vector rows. This mapping is
transactional: a square skyrmion reserves two independent rows together, while a
hexagonal skyrmion reserves the two independent rows needed for
``(1,0,0)``, ``(0,1,0)``, and ``(-1,-1,0)``.

The square skyrmion preset builds two helical terms with local wavevectors
``(1,0,0)`` and ``(0,1,0)``. The second physical q vector is generated by
rotating ``q1`` by 90 degrees in Cartesian reciprocal space about the supplied
core direction. The hexagonal preset builds three helical terms with local
wavevectors ``(1,0,0)``, ``(0,1,0)``, and ``(-1,-1,0)``; the second physical q
vector is generated by a 120 degree rotation. Bloch textures use in-plane
directions proportional to ``core x q``. Néel textures use directions
proportional to ``q``. The Fourier coefficients are always Cartesian moment
vectors in Bohr magnetons.

Normalise a texture
^^^^^^^^^^^^^^^^^^^

Linear multi-q superpositions can produce large spatial variations in ``|m|``.
The ``Magnitude and pruning`` group of the texture dialog therefore offers
opt-in magnitude normalisation: tick ``Normalise moment magnitude`` to reveal
``Threshold`` alongside the sampling ``Grid (u, v, w)`` (the grid is also
shown whenever ``Show |m| map`` or ``Custom Fourier texture`` is active), and
optionally choose a ``Pruning`` mode (``No pruning``, ``Coefficient threshold``
with ``Prune threshold``, or ``Keep strongest N`` with ``Keep N``). Normalisation
is never applied automatically; the accepted coefficients are exactly the
coefficients shown by the dialog diagnostics. The information button in this
group summarises the Fourier-modulation algorithm, practical threshold choices,
and the main caveats for near-zero moment textures.

MuFinder samples the texture on a regular reduced-coordinate grid, estimates
``1 / |m|``, Fourier transforms that correction, and convolves it with the
original texture terms:

.. math::

   (\mathbf{S}_j,\mathbf{q}_j) \mapsto
   (\mathbf{S}_j f_\mathbf{G},\,\mathbf{q}_j+\mathbf{G}).

The result is an approximate constant-magnitude texture scaled to the amplitude
entered in the dialog. It usually contains more Fourier terms than the analytic
preset, so the dialog reports term counts and sampled ``|m|`` statistics before
and after normalisation. Optional pruning can then keep terms above a
coefficient threshold or keep only the strongest ``N`` terms.

.. _magnetic-fields-muon-site:

Choose muon sites
-----------------

Calculation rows target either a stopping site from the project's Site
catalogue or a manual fractional coordinate in the active host cell:

- Click ``Add sites…`` to open the shared ``Site catalogue`` in select mode.
  Both relaxed sites (clustered representatives and individual relaxations) and
  unrelaxed UEP sites are selectable, and you may add the same site more than
  once (each row receives a unique disambiguated label) to compare different
  magnetic structures, samples, or contact couplings side by side.
- Click ``Add manual site…`` to open the manual site dialog and type a row
  label together with host-cell fractional coordinates ``(fx, fy, fz)``.

.. figure:: ../_generated/screenshots/magnetic_muon_site_dialog.webp
   :alt: The Site catalogue opened from Magnetic Fields showing relaxed and
         UEP stopping sites available for selection.

   Adding candidate stopping sites to ``Field calculations`` from the shared
   Site catalogue.

.. figure:: ../_generated/screenshots/fe_select_muon_site.webp
   :alt: The Add Manual Muon Site dialog with the octahedral site of bcc iron,
         fx 0.5, fy 0, fz 0.

   Entering the octahedral interstitial site of bcc iron as a manual fractional
   position.

A muon site must be at least 0.5 Å from every host atom, counting every
periodic image: the dipolar and contact sums diverge as the muon approaches an
ion. Manual entry refuses a closer site with a message naming the nearest atom
and its distance, for example ``Custom site is 0.15 Å from O (atom 2)``. Any
existing row whose site violates this rule shows ``incomplete`` with that
reason in its tooltip and cannot run until corrected. A field that still comes
out as NaN or infinity is never shown as a number; the row records the failure
and keeps the table clean.

UEP sites are estimates
~~~~~~~~~~~~~~~~~~~~~~~

UEP sites are the one exception to the rule that downstream workflows use
relaxed sites (see :doc:`/project_specification`). A UEP minimum is unrelaxed,
and the relaxed muon site can sit some distance from it, so a field computed
there is a quick estimate made before any relaxation has run. Rows backed by a
UEP site show ``(UEP)`` in the ``Site`` column, carry a ``⚠`` marker beside
their ``|B| (T)`` summary, display an unrelaxed-estimate banner in the results
window and distribution plot title (``(unrelaxed estimate)``), write an
``# Estimate:`` header line on export, and show ``≈`` in the project survey.
Dipolar tensors and nuclear widths computed for a UEP row carry the same note
and keep it across reloads (see `Results and persistence`_).

Correct for the relaxed structure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rows backed by a relaxed stopping site whose derived relaxed supercell is
available enable ``Correct the local field for muon-induced displacements`` in
the row's ``Configure…`` dialog; the option is disabled for UEP and manual
rows. When ticked, calculating the row applies the correction described in
:ref:`Apply muon-induced distortion corrections
<magnetic-fields-distortion-corrections>`. The ``Nuclear widths…`` dialog has
its own distortion option for the same relaxed structure (see `Calculate
nuclear relaxation`_).

.. _magnetic-fields-calculation-settings:

Set the calculation parameters
------------------------------

Numerical lattice-sum and phase-sampling parameters are chosen automatically
and recorded on each calculated result (``radius_ang``, ``cells``,
``phase_sample_count``, ``phase_sampling`` and ``histogram_bins``; see
:ref:`Multi-q Incommensurate Sampling <magnetic-fields-incommensurate-sampling>`):

- **Summation sphere:** a fixed 100 Å sphere inside an odd supercell box derived
  from the lattice plane heights with a full-cell margin on every face, so
  symmetry-equivalent sites agree to better than :math:`10^{-13}` T;
- **Exact phases:** each Fourier component's complex field is summed once and
  evaluated analytically as :math:`\cos(2\pi\theta)\mathbf{C} +
  \sin(2\pi\theta)\mathbf{S}` at every sampled phase;
- **Automatic sampling and bins:** a :math:`2^{15}` uniform grid in 1D,
  :math:`512^2` in 2D, and :math:`2^{18}` scrambled Sobol points in 3D and
  above, with :math:`\operatorname{clip}(\lfloor N / 50 \rfloor, 64, 1024)`
  histogram bins and automatic sample-halving convergence checks (see
  :ref:`Convergence Checks <magnetic-fields-convergence-checks>`);
- **Rational wavevector snapping:** when a structure is accepted in the Magnetic
  Structure Builder, wavevector components within :math:`10^{-4}` r.l.u. of
  :math:`p/n` (:math:`n \le 12`) snap automatically to the exact fraction (for
  example ``0.3333`` → ``1/3``), with a status note on the page.

Click ``Configure…`` on a calculation row (or ``Configure selected
parameters…`` for multiple rows) to edit row-level parameters, including
``Include equivalent sites``, muon-induced distortion correction, ``Hyperfine
coupling`` (in ``Å⁻³``, ``T/μB``, or ``MHz/μB``, with ``Fill from Hyperfine
Coupling…`` when a matching result exists), measured bulk magnetisation, and
the contact shell (see :ref:`Choose the contact shell
<magnetic-fields-contact-shell>`):

- ``Contact neighbours (nnn)`` (default 2, from 1 to 64), the number of
  nearest magnetic ions in the shell;
- ``Contact radius (Å)`` (default 10 Å, from 0.1 Å to 100 Å), the distance
  from the muon inside which an ion may join the shell.

When configuring multiple rows at once, fields whose values differ across the
selection show ``<mixed>`` and stay untouched unless you edit them. If measured
bulk magnetisation is enabled across a mixed selection containing rows with no
assigned sample, MuFinder applies the change to sampled rows and reports the
skipped rows in the status bar.

When a hyperfine coupling is set and the shell of the selected site (or of any
of its equivalent sites, when ``Include equivalent sites`` is ticked)
splits ions that tie for its last place and whose moments are not all equal, a
warning under the two values names the tied ions and the ``nnn`` that includes
them all. It follows the values as you change them (a typed value once it is
finished), and ``OK`` still accepts them. It checks the shell of the lattice
sum for the model's own wavevectors; a tie in a relaxed supercell is reported
on the result.

Each commensurate and distribution result records the contact coupling and
shell it used alongside the automatic numerical parameters.

.. _magnetic-fields-contact-shell:

Choose the contact shell
~~~~~~~~~~~~~~~~~~~~~~~~

The contact field is :math:`(2\mu_0/3)\,\mu_B A` times the
:math:`1/r^3`-weighted mean moment of the ``Contact neighbours (nnn)`` nearest
magnetic ions closer than the ``Contact radius``, ``muesr``'s contact rule (see
:ref:`The Contact Term <magnetic-fields-contact-term>`). If fewer ions lie
inside the radius, the shell holds only those. Choose the shell to match the
muon's bonding: a muon bonded to one magnetic ion needs one neighbour, and a
muon among four equidistant ions needs four. In a uniform ferromagnet every
moment is the same, so the contact field equals the coupling times the moment
whatever the shell.

Take whole sets of equidistant ions. When the shell's last places split ions
that tie within 10\ :sup:`-3` Å of each other and whose moments are not all equal, the
lattice sum keeps an arbitrary subset of them, which changes with the summation
box, and the contact field changes with it. MuFinder warns of such a shell
in ``Contact shell…`` and, after a calculation, under the term breakdown
of each result row it affects, for example::

   Contact shell: Contact neighbours (nnn) = 2 keeps 2 of the 4 magnetic ions
   that tie at 1.603 Å from the muon (2 × Fe 1, 2 × Mn 2), whose moments are
   not all equal, so the contact field depends on which of them the lattice
   sum keeps; nnn = 4 includes them all.

Ions are named by species and atom number in the host structure, an ion
repeated once for each of its periodic images in the tie. The warning does not
stop the calculation. Set ``Contact neighbours (nnn)`` to the number it names,
or to the number of ions before the tie, to remove it.

When the model needs more than one lattice sum (components at different
wavevectors, or a distribution, which samples each component on its own), the
shell is taken once over every magnetic ion and each component is averaged over
it, so every path gives the same contact field for the same order.

Set the demagnetising field
---------------------------

Reusable sample geometries live in the ``Samples…`` manager (opened from the
page header or from any row's ``Sample`` combo via ``Manage samples…``). Leave
a row's ``Sample`` column set to ``None`` for no demagnetising correction, or
assign any saved sample:

``Sphere``
   Uses the isotropic tensor ``diag(1/3, 1/3, 1/3)``, independent of size and
   orientation.

``Infinite plate``
   Uses the exact plate limit with demagnetising factor 1 along the plate normal
   and 0 along the in-plane directions. Choose ``Plate normal`` along
   ``Cartesian z`` (default), ``Cartesian x``, ``Cartesian y``, or perpendicular
   to a ``Crystal plane (h k l)``; in-plane orientation does not affect
   :math:`N`.

``Ellipsoid``, ``Rectangular prism``, and ``Plate from photo``
   In the ``Sample editor`` window, choose a ``Shape`` in ``Geometry and
   orientation``, enter relative lengths (``Semi-axes`` or ``Lengths``; only
   ratios affect :math:`N`), set ``Sample axes`` (see `Orient the sample`_),
   and click ``Save``. A ``Plate from photo`` traces the sample outline from a
   photograph (see `Outline a plate in a photograph`_). The editor reports the
   demagnetising tensor live beside a 3D preview showing the sample mesh and
   crystal axes ``a``, ``b`` and ``c`` (or Cartesian ``x``, ``y`` and ``z``
   without a host lattice). ``Save`` saves a new draft directly or updates the
   selected sample in place when it has unsaved changes; ``Save as`` saves a
   copy of a saved sample under the entered ``Name``.

.. figure:: ../_generated/screenshots/fe_demagnetizing_shapes.webp
   :alt: The Samples editor for bcc iron showing an Infinite plate sample with
         its demagnetising tensor and 3D preview.

   An ``Infinite plate`` sample for bcc iron: the plate normal is the ``c``
   axis, along the moment, so the demagnetising term is
   :math:`-\mu_0 M = -2.1737` T instead of the sphere's -0.7246 T.

The ellipsoid factors are exact. For semi-axes :math:`a`, :math:`b` and
:math:`c` along the sample axes,

.. math::

   N_a = \frac{abc}{3}\,R_D(b^2, c^2, a^2),

and cyclically for :math:`N_b` and :math:`N_c` (J. A. Osborn, Phys. Rev.
**67**, 351 (1945), DOI: ``10.1103/PhysRev.67.351``), where :math:`R_D` is
Carlson's symmetric elliptic integral of the second kind (B. C. Carlson, Numer.
Algorithms **10**, 13 (1995), DOI: ``10.1007/BF02198293``). The three factors
sum to one, a sphere gives :math:`\tfrac{1}{3}` along every axis, and spheroids
reproduce the prolate and oblate closed forms.

The rectangular-prism factors are exact too: MuFinder uses Aharoni's closed
form for the magnetometric factors of a rectangular prism (A. Aharoni, J. Appl.
Phys. **83**, 3432 (1998), DOI: ``10.1063/1.367113``). They sum to one, a cube
gives :math:`\tfrac{1}{3}` along every edge, and the tensor of a prism has no
off-diagonal elements along its edges.

Outline a plate in a photograph
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Real crystals are rarely ellipsoids or prisms. A plate-like crystal is often
photographed, and its size and thickness measured, so MuFinder can take its
outline from the photo:

1. In the ``Sample editor`` window, choose ``Plate from photo``
   as the ``Shape`` and click ``From photo…``. The button reads ``Edit
   outline…`` once the plate has an outline.
2. In the ``Plate from photo`` window, click ``Choose…`` and pick a photo of
   the sample taken along its normal, on a plain background. PNG, JPEG, TIFF
   and BMP files are read; a photo larger than 1024 pixels is scaled down
   first.
3. MuFinder splits the photo into sample and background at the Otsu threshold
   (N. Otsu, IEEE Trans. Syst. Man Cybern. **9**, 62 (1979), DOI:
   ``10.1109/TSMC.1979.4310076``) and takes as the sample the class covering
   most of the centre of the photo, so a dark crystal on a light card and a
   light crystal on a dark one both work. The outline is drawn over the photo,
   and the line under the fields gives its size in pixels.
4. If the outline is wrong, drag ``Threshold``; the outline is redrawn once
   the drag pauses. ``Auto`` returns it to the Otsu level. ``Invert`` swaps sample and background. ``Fill holes``, on by default,
   counts background enclosed by the sample, such as a reflection, as sample.
5. Once an outline is found, the size fields enable: enter the relative
   ``Width (along a)`` and ``Height (along b)`` of the outline's bounding box
   and the ``Thickness (along c)`` (only ratios affect :math:`N`). The corner
   indicator on the photo preview marks ``a`` horizontally right and ``b``
   vertically up. Choosing a photo sets the height from the width and the
   outline's aspect ratio; ``Match photo`` does so again after the width
   changes.
   The line under the fields warns when the outline is fewer than 8 voxels
   across, and says when the plate cannot be calculated, in which case ``Use
   outline`` stays disabled (see `How the Fourier method works`_).
6. Click ``Use outline``, then ``Save``.

The photo's horizontal axis is the sample ``a`` axis, its vertical axis (up the
photo) is the ``b`` axis, and the plate normal is the ``c`` axis, so
``Sample axes`` in ``Geometry and orientation`` places the plate in the crystal
as for any shape: set ``Normal (h k l)`` to the face of the plate. An outline
that is empty or covers the whole photo is reported under the fields, and ``Use
outline`` stays disabled until the threshold or ``Invert`` finds the sample.

.. figure:: ../_generated/screenshots/fe_plate_photo_outline.webp
   :alt: The Plate from Photo window with a dark hexagonal platelet outlined in
         red on a light background, at the automatic threshold 128.8, width 5,
         height 3.5408 and thickness 0.1.

   A synthetic photo of a hexagonal platelet. The glare spot is enclosed by
   the sample, so ``Fill holes`` keeps it inside the outline.

.. figure:: ../_generated/screenshots/fe_photographed_plate.webp
   :alt: The Sample editor window with Plate from photo chosen,
         the tensor of the platelet with N along c of 0.92618 and its trace 1,
         and the voxelised platelet in the preview.

   The same platelet as a ``Plate from photo`` of bcc iron aligned with the
   Cartesian axes ``(x, y, z)``. The line under the tensor gives its trace, the
   number of voxels and the FFT box. The window calculates off the main thread
   and shows a busy dialog with a ``Cancel`` button if this takes noticeably
   long. ``Cancel`` stops the calculation at its next stage, within a second or
   two, and frees the memory it was using.

MuFinder saves the outline with the project, at up to 256 pixels along its
longer side, with the photo's path and the segmentation settings. The tensor
needs only the saved outline, so a project still calculates after the photo
moves; ``Edit outline…`` then shows the saved outline instead of the photo,
and choosing the photo again re-enables the threshold controls. An
incommensurate distribution records the sample it was calculated with, naming
the outline by its size and SHA-256 digest rather than storing another copy.

Orient the sample
~~~~~~~~~~~~~~~~~

A real crystal is cut or grown with a face on some :math:`(hkl)` plane and an
edge along some :math:`[uvw]` direction, so the principal axes of its shape are
not, in general, the Cartesian axes of the host lattice. ``Geometry and
orientation`` in the ``Sample editor`` window adapts its orientation controls
to the chosen shape:

- A ``Sphere`` is isotropic, so orientation controls are hidden.
- An ``Infinite plate`` offers a single ``Plate normal`` choice: ``Cartesian
  z``, ``Cartesian x``, ``Cartesian y`` or ``Crystal plane (h k l)``. Choosing
  ``Crystal plane (h k l)`` shows only ``Normal (h k l)`` and computes
  :math:`N = \hat{\mathbf{n}}\hat{\mathbf{n}}^\mathsf{T}` perpendicular to that
  plane; in-plane orientation does not affect :math:`N`.
- An ``Ellipsoid``, ``Rectangular prism``, ``Plate from photo`` or API-created
  ``Voxel grid`` sets its axes through ``Sample axes``:

``Cartesian axes (x, y, z)``
   The sample axes ``a``, ``b`` and ``c`` lie along Cartesian ``x``, ``y``
   and ``z`` of the host lattice vectors, and the tensor is diagonal. The
   ``Normal (h k l)`` and ``In-plane [u v w]`` fields are hidden while this
   choice is active and keep their values for when you switch back.

``Crystal directions``
   The sample ``c`` axis is normal to the plane in ``Normal (h k l)``, taken
   through the reciprocal lattice as :math:`h\mathbf{a}^* + k\mathbf{b}^* +
   l\mathbf{c}^*`. The sample ``a`` axis lies along ``In-plane [u v w]``,
   :math:`u\mathbf{a} + v\mathbf{b} + w\mathbf{c}`, and ``b`` completes a
   right-handed set. Indices may be negative or fractional.

With crystal directions the tensor in the crystal frame is
:math:`R\,\mathrm{diag}(N_a, N_b, N_c)\,R^\mathsf{T}`, where the columns of the
rotation :math:`R` are the sample axes, so it has off-diagonal elements and the
demagnetising field is no longer parallel to the magnetisation. The preview
shows the shape rotated against the crystal axes.

When ``[u v w]`` is not perpendicular to the normal, MuFinder keeps the normal
exactly and uses the component of ``[u v w]`` in the plane as the ``a`` axis;
the hint under the fields reports the angle between the two directions. A
direction parallel to the normal, a zero index triplet or a blank index is
reported there instead, and ``Save`` stays disabled until it is fixed.
Orienting by crystal directions or crystal plane needs a host structure.
Without one, ``Sample axes`` cannot be changed and ``Crystal plane (h k l)`` is
unavailable: a new sample stays aligned with Cartesian axes, and a sample
already oriented by crystal directions keeps them.

A sample whose rotation was saved without crystal directions, for example one
set up through the Python API, opens with ``Saved rotation`` selected, which
keeps that rotation (the ``Shape`` column tooltip in ``Saved samples`` then
reports ``Sample axes follow a saved rotation matrix.``, or ``Plate follows a
saved rotation.`` for an infinite plate). Choosing another option replaces it.

The orientation is saved with the project as the Miller indices, so it follows
the host lattice. In ``Sample editor``, the ``Saved samples`` table's ``Shape``
column tooltip reports them (for example ``Ellipsoid: Normal to (1 1 0),
in-plane axis along [0 0 1].`` or ``Infinite plate: Plate normal perpendicular
to (1 1 0).``).

.. figure:: ../_generated/screenshots/fe_oriented_demagnetizing_sample.webp
   :alt: The Sample editor window for bcc iron with an oblate
         ellipsoid of semi-axes 4, 4 and 0.5, normal (1 1 0) and in-plane axis
         [0 0 1], and a tensor with off-diagonal elements 0.37315.

   A disc of bcc iron cut with its faces on :math:`(110)` and its ``a`` axis
   along :math:`[001]`. The disc's large factor :math:`N_c = 0.8309` acts
   along :math:`[110]`, so the tensor has
   :math:`N_{xx} = N_{yy} = (N_b + N_c)/2 = 0.4577` and
   :math:`N_{xy} = (N_c - N_b)/2 = 0.3732`; along the moment, :math:`[001]`,
   it is the small in-plane factor 0.0846.

Use a measured bulk magnetisation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default MuFinder takes the bulk magnetisation from the magnetic model (see
`How the demagnetising field is calculated`_). To use a measured value instead,
for example from magnetometry on the same sample under the same conditions:

1. Tick ``Measured bulk magnetisation`` in the row below the ``Demagnetising
   field`` row.
2. Enter the three Cartesian components, ``x``, ``y`` and ``z`` in the frame of
   the host lattice vectors, in Bohr magnetons per formula unit (μB/f.u.). The
   formula unit is the reduced formula of the host's non-muon atoms, which the
   row names, for example ``μB per Fe2O3``; the cell holds :math:`Z` of them,
   the greatest common divisor of its element counts.

.. figure:: ../_generated/screenshots/fe_measured_magnetisation.webp
   :alt: The Calculation card for bcc iron with a measured bulk magnetisation of
         2 muB per Fe along z ticked, a sphere, and a demagnetising field of
         -0.659 T.

   A measured magnetisation of 2.0 μB per Fe along ``z`` (an illustrative
   value for a sample short of saturation) replaces the model's 2.2 μB, so the
   sphere's demagnetising term is -0.6587 T.

MuFinder then uses

.. math::

   \mathbf{M}_\mathrm{meas} = \frac{Z\,\mathbf{m}_\mathrm{f.u.}\,\mu_B}{V_\mathrm{cell}},

so a supercell of the host gives the same field as its primitive cell. A
magnetisation quoted per magnetic ion becomes μB/f.u. by multiplying by the
number of magnetic ions in the formula unit. An empty component counts as zero,
and a component that is not a finite decimal number stops the calculation with
an error. The measured value replaces the model value on both the commensurate
and incommensurate paths, and has no effect when
the demagnetising field is ``None``. Unticking the box returns to the model value
and keeps the entered components. An incommensurate distribution records the
value it used with its calculation parameters, or none when it used the model
value.

Internal fields only
~~~~~~~~~~~~~~~~~~~~

Magnetic Fields calculates internal fields only (``Dipolar``, ``Lorentz``,
``Contact``, ``Demagnetising``, and ``Distortion correction`` when a relaxed
supercell is used). External applied fields are purely additive and are
configured on the :doc:`/user_guide/polarisation` page so one internal-field
calculation serves arbitrary applied-field scans and multi-site combinations.
Legacy saved field results that carry a non-zero ``applied_T`` vector still
display their ``Applied`` row in the breakdown and simulate identically on
``Polarisation``.

How the demagnetising field is calculated
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MuFinder follows the ``muesr`` convention
(`muesr basic theory <https://muesr.readthedocs.io/en/latest/Intro.html>`_),
which splits the dipolar field of the whole sample into three terms:

.. math::

   \mathbf{B}_\mathrm{dip}' =
   \mathbf{B}_\mathrm{dip} + \mathbf{B}_\mathrm{Lor} + \mathbf{B}_\mathrm{demag}.

``Dipolar`` is the explicit sum over the ions inside the Lorentz sphere around
the muon. The ions outside it are treated as a magnetised continuum, whose field
at the muon comes from two surfaces:

- the surface of the Lorentz sphere gives the ``Lorentz`` field,
  :math:`\mathbf{B}_\mathrm{Lor} = \mu_0 \mathbf{M}_\mathrm{Lor} / 3`. ``muesr``
  takes :math:`\mathbf{M}_\mathrm{Lor}` as the sum of the moments inside the
  sphere divided by its volume. For order modulated at ``q != 0`` the continuum
  also gives a field along ``q``, which MuFinder adds to the ``Lorentz`` term
  (see :ref:`magnetic-fields-continuum`);
- the surface of the sample gives the ``Demagnetising`` field,

  .. math::

     \mathbf{B}_\mathrm{demag} = -\mu_0 N \mathbf{M}_\mathrm{meas},

  where :math:`\mathbf{M}_\mathrm{meas}` is the bulk magnetisation of the sample
  (S. J. Blundell, Contemp. Phys. **40**, 175 (1999), DOI:
  ``10.1080/001075199181521``).

``muesr`` leaves :math:`\mathbf{M}_\mathrm{meas}` to the user, because it
depends on the sample and the experiment. By default MuFinder takes it from the
magnetic model: it is the moment per unit cell of the uniform part of the order,
the Fourier components whose wavevector is a reciprocal lattice vector, divided
by the cell volume. Every other component averages to zero over the sample, so
an antiferromagnet or a helix has no demagnetising field, whatever Lorentz field
the finite sphere leaves. This assumes the sample is a single magnetic domain,
or is saturated by an applied field. A multidomain ferromagnet in zero field has
a smaller bulk magnetisation, and the model value overestimates its
demagnetising field.

For a sphere, :math:`N = \tfrac{1}{3}`, so a single-domain sample's Lorentz and
demagnetising fields cancel up to the difference between
:math:`\mathbf{M}_\mathrm{Lor}` and :math:`\mathbf{M}_\mathrm{meas}`. That
difference comes from counting the ions inside a finite sphere and shrinks as the
sphere grows; it is under 0.1 % of the Lorentz field in the
:doc:`worked examples </user_guide/magnetic_fields_theory>`. For an infinite
plate magnetised along its normal, :math:`N = 1` and the two terms sum to about
:math:`-2\mu_0 \mathbf{M}_\mathrm{meas} / 3`.

This correction is a field-level contribution only. It does not simulate spectra
or time-dependent polarisation. The bulk magnetisation does not depend on the
muon site or on the magnetic phase, so the demagnetising field is the same for
every site of a commensurate calculation and for every sampled phase point of an
incommensurate distribution; it is added before applied fields and histograms
are formed.

.. _demagnetizing-fourier-method:

How the Fourier method works
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A plate from a photo, or a voxel grid given through the Python API (see
:doc:`/api/using_mufinder`), has no closed-form tensor. MuFinder computes it in
Fourier space (M. Beleggia and M. De Graef, J. Magn. Magn. Mater. **263**, L1
(2003), DOI: ``10.1016/S0304-8853(03)00238-5``). The shape function
:math:`D(\mathbf{r})`, 1 in the sample and 0 outside, is laid on a voxel grid
whose voxels may have a different edge along each axis, so a thin plate can be
a few voxels thick. Its fast Fourier transform is the shape amplitude
:math:`D(\mathbf{k})`, the local tensor is

.. math::

   N_{ij}(\mathbf{k}) = D(\mathbf{k})\,\frac{k_i k_j}{k^2},

with :math:`D(0)/3` on the diagonal at :math:`\mathbf{k} = 0`, and the
calculation uses its average over the sample, the magnetometric tensor

.. math::

   \langle N_{ij} \rangle = \frac{1}{V\,V_\mathrm{box}}
   \sum_{\mathbf{k}} |D(\mathbf{k})|^2\,\frac{k_i k_j}{k^2},

where :math:`V` is the sample volume and :math:`V_\mathrm{box}` that of the
FFT box. By Parseval's theorem the trace of :math:`\langle N \rangle` is 1,
and the window reports it as ``Tr N``.

Like the closed forms, the result is an average over the sample. Inside a
shape that is not an ellipsoid the local tensor varies from point to point,
most near edges and corners, so the field at a muon near a surface differs
from the averaged value.

The resolution is fixed, so a calculation has no numerical settings:

Padding
   The FFT treats the box as periodic, so the sample sits in a lattice of its
   own images. The box spans 4 times the longest sample edge for a plate from a
   photo, and 2.5 times for a voxel grid, whose FFT holds the whole box in memory.
   It spans that along every axis, not along each axis separately: a thin plate
   padded only through its thickness would sit in a stack of plates one
   thickness apart and behave like bulk.
Voxels of a plate from a photo
   256 voxels span the sample's longest edge, thickness included, and the other
   edges take the same voxel edge, rounded and at least 1 voxel, so the voxels
   are close to cubes. The layers of a plate are identical, so its shape
   amplitude is the outline's times that of a column of layers, and the sum
   takes one 2-D FFT and a loop along :math:`k_z`. It is the same number as the
   FFT of the whole box, to rounding, in a fraction of the time and memory.

The trace is a check on the calculation: a tensor whose ``Tr N`` differs from 1
by more than 1 % is refused rather than used.

These plates, against their closed forms, show what to expect. The thinnest are
limited by their single flat layer, and curved outlines by the steps along their
edge:

.. list-table::
   :header-rows: 1

   * - Thickness / longest in-plane edge
     - Square plate, largest error in a factor
     - Circular plate, largest error in a factor
   * - 1/10000
     - 0.00019
     - 0.00017
   * - 1/1000
     - 0.00052
     - 0.00038
   * - 1/50
     - 0.00000
     - 0.00016
   * - 1/10
     - 0.00006
     - 0.00002
   * - 1/2
     - 0.00018
     - 0.00007
   * - 1
     - 0.00000
     - 0.00011
   * - 3/2
     - 0.00014
     - 0.00021
   * - 10
     - 0.00001
     - 0.00030

An outline a few voxels across is coarser, since 256 voxels along the longest
edge leave few across a narrow side. Over rectangles 1 x b, from b to b/20 thick,
the largest error in a factor is:

.. list-table::
   :header-rows: 1

   * - Voxels across b
     - 1
     - 2
     - 3
     - 4
     - 5
     - 6
     - 7
     - 8
     - 9
     - 10
     - 13
     - 26
   * - Largest error
     - 0.055
     - 0.033
     - 0.022
     - 0.017
     - 0.013
     - 0.011
     - 0.009
     - 0.008
     - 0.007
     - 0.006
     - 0.003
     - 0.001

The window warns when the narrow side of the outline's bounding box is below 8
voxels, where the largest error passes about 0.01. There is no step there: a
rectangle 8 voxels across is not warned about and can be off by 0.008, against
0.009 at 7. A ``Rectangular prism`` has a closed form and is exact for a
rectangular sample.

The warning reads only the bounding box, so it cannot see a slender shape inside
a wide box. Measured on slivers at 30 and 45 degrees and on rings, the largest
error in a factor is about 0.07 for a feature about 1 voxel wide, 0.04 at 2 to 3
voxels, and 0.02 at 5 to 7. A photo of such a sample gets no warning.

A plate's longest edge can be at most 10000 times its thickness. By then an
``Infinite plate`` is within 0.0007 of a square plate's factor along the normal,
and the refusal gives the figure, rounded up, for the plate in hand. The quick ``Infinite
plate`` has its normal along ``c``, so for a plate oriented otherwise choose a
``Rectangular prism``, which keeps the orientation. The limit on the time taken
also refuses a needle or rod whose length is more than about 2000 times its
width. On a desktop computer a plate typically takes about 0.3 s, one at the
thickness limit about 10 s, and the largest box allowed, a rod near that length,
about 25 s and 2 GB. A ``Voxel grid`` from the Python API takes the FFT of the whole box, which
holds at most 268 million voxels and about 4 GB; a larger box, or an allocation
that fails, is refused.

.. _magnetic-fields-distortion-corrections:

Apply muon-induced distortion corrections
-----------------------------------------

A muon displaces the host ions around it, so the dipolar and contact fields at
the relaxed site differ from the fields computed for the pristine host. To
correct for it:

1. Add a relaxed stopping site via ``Add sites…`` (see `Correct for the
   relaxed structure`_).
2. Click ``Configure…`` on that row and tick ``Correct the local field for
   muon-induced displacements``.
3. Leave ``Include equivalent sites`` ticked (the default) to expand the orbit
   and group equivalent ``|B|`` values, or untick it to evaluate one site.
4. Run ``Calculate all`` or ``Calculate selected``. Open the row's results
   window to read the ``Distortion correction`` term beside the other field
   terms; the vector total includes the correction.

.. figure:: ../_generated/screenshots/cof2_magnetic_fields_page.webp
   :alt: The Magnetic Fields page for the CoF2 antiferromagnet at the relaxed 4c
         site: a distortion-corrected field along c, with dipolar and distortion
         correction terms in the breakdown.

   A distortion-corrected field at the CoF₂ 4c site; the relaxed structure is
   synthetic (see :doc:`/user_guide/examples/cof2`).

The correction applies to commensurate fields and to every phase sample of an
incommensurate distribution. A distribution has no separate distortion term: its correction is
included in the ``Dipolar`` and ``Contact`` terms of the breakdown, and its row
reads ``distribution mean (distortion-corrected)`` in the ``Result`` column, also
after the project is reopened. Dipolar
tensors always use the pristine host. The Lorentz and demagnetising terms depend
on the bulk magnetisation, so they keep their pristine values.

MuFinder corrects the converged pristine lattice sum with the finite-cell change
from the ion displacements in the representative relaxed supercell:

.. math::

   \mathbf{B}_\mathrm{dip,corrected} =
   \mathbf{B}_\mathrm{dip}(\mathrm{pristine}) +
   \sum_{i \in \mathrm{cell}}
   \left[\mathbf{B}_i(\mathbf{r}_i + \mathbf{u}_i) - \mathbf{B}_i(\mathbf{r}_i)\right],

where :math:`\mathbf{r}_i` runs from the muon to the pristine site of host ion
:math:`i`, :math:`\mathbf{u}_i` is that ion's displacement relative to the
muon, and :math:`\mathbf{B}_i` is the point-dipole field of the moment the
magnetic model assigns to the pristine site. Every ion of the relaxed
supercell enters the sum; ions with no moment contribute nothing.

For an order that is not commensurate with the relaxed supercell, each Fourier
component :math:`c` with coefficients :math:`\mathbf{F}_c` and propagation
vector :math:`\mathbf{q}_c` gives a complex change

.. math::

   \Delta\mathbf{B}_c = \sum_{i \in \mathrm{cell}}
   \left[\mathsf{D}(\mathbf{r}_i + \mathbf{u}_i) - \mathsf{D}(\mathbf{r}_i)\right]
   \mathbf{F}_{c,i}\, e^{-2\pi i\, \mathbf{q}_c \cdot \mathbf{L}_i},

where :math:`\mathsf{D}` is the point-dipole tensor and :math:`\mathbf{L}_i` the
lattice translation of ion :math:`i`'s pristine site, so that each ion carries the
moment :math:`\operatorname{Re}[\mathbf{F}\,e^{-2\pi i\,\mathbf{q}\cdot\mathbf{L}}]`
of its pristine site. Shifting the component's order by a phase
:math:`\theta_c` turns, as a phase sample of a distribution does, changes the
field by :math:`\operatorname{Re}[e^{-2\pi i \theta_c}\,\Delta\mathbf{B}_c]`.
MuFinder adds that change directly to the component's complex harmonic
coefficients, so every sampled phase and the convergence checks include the
correction. A commensurate row at :math:`\mathbf{r} + \mathbf{T}` takes the phase
:math:`\theta_c = \mathbf{q}_c \cdot \mathbf{T}`.

When a ``Hyperfine coupling`` :math:`A` is set, the contact term is corrected
too. The correction is the contact field (see :ref:`Choose the contact
shell <magnetic-fields-contact-shell>`) with the shell chosen from the displaced
positions minus the contact field with the shell chosen from the pristine
sites, both by the same ``Contact neighbours`` and ``Contact radius`` as the
lattice sum. This is a rough correction: it tracks which ions
are in the shell and their distances through the weights, but a real hyperfine
coupling changes with the muon-ion distance in a way a single coupling cannot
describe. A coupling calculated for the relaxed structure, for example by DFT,
supersedes it. The relaxed supercell must hold the whole contact shell: when the
shell reaches past the largest sphere about the muon that the supercell holds,
the calculation stops and asks for a larger relaxed supercell, a smaller
``Contact radius`` or fewer ``Contact neighbours``. A shell that runs out of
ions inside the radius reaches to the radius itself, so a smaller radius brings
it inside the supercell. When the displaced shell splits ions that tie for its
last place and whose moments are not all equal, the correction keeps the first of them
and the result warns, as for the lattice sum, with the warning prefixed ``In
the relaxed supercell``.

MuFinder pairs the relaxed supercell with the pristine host before it sums
anything, and reports the first check that fails:

- the relaxed lattice must be an integer supercell of the host lattice with a
  positive determinant, so the correction cell is finite;
- the relaxed structure must hold exactly one muon marker and, for every
  element, the host-atom count of that supercell of the pristine host;
- host ions are paired first against the pristine host in Cartesian distance
  over neighbouring periodic images to determine the rigid cell drift;
- the selected site must lie within 0.5 Å of the relaxed muon after removing
  rigid host drift and lattice translations, so the correction belongs to the
  site being calculated (sites stored in either the pristine host frame or the
  raw drifted frame of the relaxed cell are accepted and aligned into the
  pristine host frame);
- every displaced ion is paired with the nearest pristine site of its
  element, and no two ions may share a pristine site.

The supercell is recentred on the muon and expressed in the pristine host
frame. Ion vectors start at the relaxed muon and pristine vectors at the
pristine-frame muon site, so a rigid drift of the relaxed cell cancels while
both the raw relaxed muon coordinate, the drift-removed host-frame muon
coordinate, and the unweighted host-ion centroid shift remain available on
``MuonDistortion``. Both the pristine base lattice sums and any
``Include equivalent sites`` expansion start from that drift-corrected
pristine-frame representative, so the reported ``muon_position``, equivalent
site set, and local fields are consistent with the finite-cell distortion
correction.

With ``Include equivalent sites``, each symmetry-equivalent site receives the
correction carried to it by the host symmetry operation that maps the
drift-corrected representative onto it: the displacement pattern is rotated with
the operation, and the moments are evaluated at the mapped pristine sites. The
magnetic order is not part of the host symmetry, so equivalent sites can
receive different corrections.

.. _magnetic-fields-dipolar-tensors:

Calculate a dipolar tensor
--------------------------

The ``Dipolar tensor…`` action opens a compact tensor workflow without adding
more controls to the main Magnetic Fields tab. A dipolar tensor calculation
requires a muon position and a set of magnetic-ion positions; it does not require
a particular magnetic structure or moment direction. MuFinder therefore reuses
the selected muon site from the Magnetic Fields page and lets you choose which
host atoms should be treated as magnetic ions.

1. Right-click a calculation row in ``Field calculations`` and choose
   ``Dipolar tensor…`` (or click ``Dipolar tensor…`` in the footer of that
   row's results window).
2. In the ``Magnetic ions`` group choose the magnetic ions: ``Atoms with
   assigned moments``, ``All atoms``, ``Element``, ``Equivalent site`` or
   ``Atom indices`` (counted from 1 in the host's atom order, like the
   magnetic-structure builder and the ``Equivalent site`` labels). When the
   row's assigned magnetic structure already contains enabled components with
   non-zero moments, the dialog defaults to the atoms targeted by those
   components. If no atoms currently have assigned moments, MuFinder does not
   guess: the ``Calculate`` button stays disabled until you explicitly select
   magnetic ions.
3. Optionally tick ``Include equivalent muon sites``.
4. Click ``Calculate``.
5. Read the ``Most recent result`` group and choose the ``Units``: ``T/μB``,
   ``MHz/μB``, or ``Å⁻³``, matching the hyperfine-coupling unit choices.

.. figure:: ../_generated/screenshots/dipolar_tensor_dialog.webp
   :alt: The Dipolar Tensor dialog with atom 1, the corner Co of CoF2,
         and its diagonal dipolar tensor at the 4c site in T per muB.

   The corner-sublattice tensor at the CoF₂ 4c site.

The result is shown inside the tensor dialog rather than the field results
window. Each selected or symmetry-equivalent muon site receives one ``3 x 3``
tensor. The dialog keeps the most recent tensor result for that calculation
row and restores it when reopened.

``muesr`` returns the lattice sum
:math:`\sum (3\hat{\mathbf{r}}\hat{\mathbf{r}} - 1)/r^3` in ``Å⁻³``; MuFinder
multiplies it by :math:`\mu_0 \mu_B / (4\pi\,\text{Å}^3) = 0.9274` T/μB, so the
tensor applied to a moment in μB gives the dipolar field in tesla. The ``Å⁻³``
display uses the hyperfine-coupling convention,
:math:`\mathbf{B} = (2\mu_0/3)\,\mu_B A\,\mathbf{m}`, so it shows the contact
coupling that would give the same field rather than ``muesr``'s raw lattice sum.

Only tensor-relevant numerical settings are shown in this workflow. The tensor
dialog reports the lattice-summation supercell used for the calculation, but it
does not expose incommensurate phase sampling, histogram bins, demagnetising
field shape, or hyperfine coupling because those settings do not affect a
dipolar tensor. This keeps tensor coupling analysis separate from finite
dipolar-field and incommensurate field-distribution calculations while still
sharing the same host structure and muon-site selection.

Calculate nuclear relaxation
----------------------------

The ``Nuclear relaxation…`` action estimates static nuclear dipolar
linewidths for the selected muon site. It is available whenever a host
structure and muon site are selected, and does not require an electronic
magnetic model. MuFinder sums the second moment of the nuclear dipolar field
at the muon (J. H. Van Vleck, Phys. Rev. **74**, 1168 (1948), DOI:
``10.1103/PhysRev.74.1168``) over the natural-abundance isotopes of each
element, from bundled isotope data.

1. Right-click a calculation row in ``Field calculations`` and choose
   ``Nuclear widths…`` (or click ``Nuclear widths…`` in the footer of that
   row's results window).
2. In the ``Mode`` group choose the ``Field regime`` (``Zero field`` or
   ``Transverse field``) and the ``Sample`` (``Polycrystal`` or ``Single
   crystal``). The four supported modes are zero-field single crystal,
   zero-field polycrystal, transverse-field single crystal and
   transverse-field polycrystal.
3. For a single crystal, enter the ``Crystal-axis direction`` as ``x``, ``y``
   and ``z`` components (default ``0, 0, 1``). They are normalised before
   calculation. In TF this direction is the applied-field axis. In ZF it is the
   initial muon-polarisation axis. Polycrystal modes use analytical
   orientational averages and ignore the direction inputs.
4. Optionally untick elements under ``Elements`` to leave their nuclei out of
   the sum. Every element of the host is ticked by default;
   ``Calculate`` refuses to run with none ticked. The choice is saved with the
   other options.
5. For a ZF mode, optionally tick ``Include ZF quadrupolar correction``. The
   quadrupolar correction is available only for ZF modes.
6. If the selected site comes from a structural-relaxation cluster and the
   representative relaxed structure is still available, optionally tick
   ``Apply muon-induced distortion correction``. It is available when the
   selected relaxation-cluster site has a derived distorted structure.
7. Click ``Calculate``.

.. figure:: ../_generated/screenshots/nuclear_relaxation_dialog.webp
   :alt: The Nuclear Relaxation dialog with a zero-field polycrystal result at
         the CoF2 4c site, the distortion correction applied, and its Co and F
         contributions.

   A zero-field polycrystal width at the distortion-corrected CoF₂ 4c site.

The ``Results`` group reports :math:`\sigma` in :math:`\mu\mathrm{s}^{-1}`,
:math:`\sigma^2` and :math:`M_2` in :math:`\mu\mathrm{s}^{-2}`, equivalent
field width :math:`\Delta B` in Tesla, the explicit sum radius in Å to one
decimal at most (the row's tooltip says it is the largest of the elements'), the number
of nuclei in that sum, the elements included (``All`` when none was left out), and
element-resolved :math:`\sigma^2` contributions. For ZF
single-crystal calculations it also reports the perpendicular and parallel
widths :math:`\sigma_\perp^2` and :math:`\sigma_\parallel^2`.

All ZF widths use the Kubo-Toyabe per-component convention: :math:`\sigma^2`
is the variance :math:`\Delta^2 = \gamma_\mu^2 \langle B_i^2 \rangle` of a
single Cartesian field component, the quantity that enters the Kubo-Toyabe
polarisation function. In this convention the transverse single-crystal width
is :math:`\sigma_\perp^2 = \gamma_\mu^2 \langle B_x^2 + B_y^2 \rangle / 2` and
the longitudinal width is
:math:`\sigma_\parallel^2 = \gamma_\mu^2 \langle B_z^2 \rangle`, with
:math:`z` along the initial muon polarisation. The orientational (powder)
average of both single-crystal widths therefore equals the ZF polycrystal
width of R. S. Hayano *et al.*, Phys. Rev. B **20**, 850 (1979), DOI:
``10.1103/PhysRevB.20.850``, so single-crystal and
polycrystal results share one normalisation.

The sum over nuclei has no radius or tolerance to set. MuFinder sums every
nucleus within :math:`R` of the muon explicitly, with the cells to visit found
from the plane spacings of a reduced basis, so the choice of basis does not matter,
however skewed the cell. Each element has its own :math:`R`: 20 Å, or five mean
spacings of that element's nuclei when they are sparser than that allows, as for
one nucleus in a 16 Å cell or a dilute dopant, and at least twice the distance to
the nearest of them, for a muon in the vacuum of a slab. ``Explicit sum radius``
reports the largest. The nuclei beyond :math:`R` are a uniform
continuum of density :math:`n_w = \sum_\text{cell} w / V`, with
:math:`w = \sum_\text{isotopes} c\,\gamma^2 I(I+1)` per nucleus for abundance
:math:`c`, so their share of the sum has an exact integral:

.. math::

   \sum_{r > R} \frac{w}{r^6} \approx \int_R^\infty \frac{n_w}{r^6}\, 4\pi r^2\, \mathrm{d}r
   = \frac{4\pi n_w}{3 R^3}.

This tail is isotropic. It adds to the single-crystal widths along every
direction exactly what it adds to the polycrystal width of the same regime. The
sum with its tail matches a direct sum to 100 Å to about 0.001 % in
:math:`\sigma` for the Fe, MnSi and CoF₂ hosts of the worked examples and for a
sheared copper cell, and to about 0.05 % for one copper nucleus in a 16 Å cell.

The tail assumes nuclei in every direction, which a slab does not have. For a
muon at or inside a realistic surface this does not matter: in a six-layer copper
slab, a muon between the middle layers or 1.5 Å above the surface is within
0.004 % in :math:`\sigma`. Far out in the vacuum the single-crystal widths are
off by up to 2 %, on very small widths: in a two-layer copper slab, 15 Å above the
surface, +1.7 % along (0, 0, 1) and −2.0 % along (1, 1, 1).

With the distortion correction ticked, MuFinder pairs the relaxed supercell
with the active host exactly as for the dipolar field, with the same checks (see
:ref:`Apply muon-induced distortion corrections
<magnetic-fields-distortion-corrections>`), places the displaced and pristine
ions around a muon at the centre of the correction cell, and adds the local
finite-cell correction to the pristine lattice sum:

.. math::

   \sigma^2_\mathrm{corrected} =
   \sigma^2_\mathrm{undistorted} +
   \sigma^2_\mathrm{distorted,sc} -
   \sigma^2_\mathrm{pristine,sc}.

The isotope table is bundled as MuFinder package data for reproducibility.
Natural abundances are used; isotope-enrichment editing and field-dependent TF
quadrupolar linewidth models are not part of this workflow.

Results and persistence
-----------------------

.. figure:: ../_generated/screenshots/fe_magnetic_workspaces.webp
   :alt: The Magnetic Fields page for bcc iron with multiple calculation rows
         (octahedral and tetrahedral sites) and a non-modal Results window open
         beside the table.

   Comparing multiple candidate sites of bcc iron
   (:doc:`/user_guide/examples/fe`) side by side in ``Field calculations`` with
   a row's non-modal results window open.

Each host stores its own durable ``SavedMagneticStructure`` models
(``entities/magnetic_structures/<id>.json``), ``SavedSample`` geometries
(``entities/magnetic_samples/<id>.json``), and ``MagneticFieldRow``
calculations (``entities/magnetic_field_rows/<id>.json``). Use ``Duplicate``
from a row's context menu to copy a row's site, structure, sample, and
parameters into a new row for side-by-side comparison; removing a row asks for
confirmation and removes its owned ``Result`` records (``magnetic_field``,
``magnetic_dipolar_tensor``, and ``nuclear_relaxation``) while closing any
open results window for that row.

Multiple non-modal results windows can stay open simultaneously to compare
different rows; they refresh automatically when their row is recalculated or
edited, and close automatically when their row is removed, the active host
switches, or the project closes.

Every result records the muon-site source (``uep_clustering``,
``relaxation_clustering``, or ``custom``) and the input fingerprint of the row
when it was calculated. Changing a row's site, magnetic structure, sample, or
parameters changes its fingerprint so the row transitions to ``edited`` while
keeping its stored result visible until you recalculate.

.. _older-method-results:

Results from an older method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A correction to a calculation can change what the same inputs give, so every
result records the version of the method that calculated it. A stored result
from an older version, or with no version recorded, shows a ``⚠`` marker in
the ``|B| (T)`` column and a banner reading ``Calculated with an older method.
Calculate to update.`` in the row's results window, ``Dipolar tensor`` dialog,
and ``Nuclear widths`` dialog.

The banner means the numbers shown may differ from what the same inputs give
now. A correction marks only the results it touches (plate-from-photo tensor
version, commensurate translation-list version, reciprocal-equivalent phase
version, and host-moment placement version). MuFinder never rewrites or
recalculates stored results on its own; running ``Calculate`` replaces them
with new numbers and clears the banner.

The mark follows older field values wherever they go: the distribution plot
title ends in ``(older method)``, its ``Export data…`` file carries an ``# Older
method:`` header line, the project survey's local-field marker ends in
``(older)``, and a polarisation simulation that used older fields says so on
the :doc:`polarisation` page and in its export until rerun.

For developers: ``Result`` records of type ``magnetic_field``,
``magnetic_dipolar_tensor``, and ``nuclear_relaxation`` belong to no
calculation run and carry ``data["owner"] == "magnetic_field_row:<row_id>"``
(legacy ``magnetic_fields`` and workspace owners remain readable). See
:doc:`/persisted_data` for the method-version keys and
:doc:`/compatibility_policy` for the owner bridge and Schema 10 → 11 migration
rules.

Dependency handling
-------------------

``muesr`` and ``muLFC`` are optional scientific backends for periodic local-field
calculations. MuFinder imports these engines only when a calculation requires
them, so an environment without those packages raises a clear dependency error in
the Magnetic Fields workflow rather than failing during application startup. The
packaged desktop builds install these optional backends when they are available
for the target platform. On Windows, MuFinder follows the older project build
strategy and installs ``muLFC`` from the upstream Git source because PyPI does
not currently publish a Windows wheel or source distribution for that backend.
MuFinder keeps the released ``muesr`` working on every Python version it
supports.

Current scope
-------------

The implemented workflow covers the propagation-vector data model, the
magnetic-structure builder and multi-q texture dialogs, commensurate local
fields with optional muon-induced distortion corrections, incommensurate field
distributions with convergence checks, dipolar tensors, demagnetising
corrections, applied fields, and nuclear dipolar linewidths. The
:doc:`polarisation` page simulates the muon polarisation and its spectrum from
these results; the library also provides the reference relaxation functions (see
:doc:`/api/using_mufinder`). Distortion corrections apply to commensurate fields
and incommensurate field distributions; dipolar tensors always use the pristine
host.

.. toctree::
   :hidden:

   magnetic_fields_theory
