Polarisation
============

The ``Polarisation`` tab inside :doc:`magnetic_fields` turns the local fields
from ``Local fields`` into what a μSR experiment measures: the muon-spin
polarisation :math:`P(t)` and its Fourier spectrum. A simulation can combine
the field results of any completed calculation rows on ``Local fields``, each
weighted, so a signal from several inequivalent muon sites is one simulation.
Every simulation is kept in the project, scoped to its active host structure.

From fields to a signal
-----------------------

``Local fields`` computes internal local fields only: magnetic structure, muon
site, contact coupling and sample shape. ``Polarisation`` describes the
experiment: geometry, applied field along the beam, sample type and crystal
orientation, static nuclear dipolar fields, dynamics and the time window. The
applied field is added directly to the internal fields under the rigid-moment
assumption; a soft ferromagnet whose moments rotate with an applied field needs
a field-dependent magnetic structure or measured magnetisation on ``Local
fields``.

Before you start
----------------

Calculate fields on the ``Local fields`` tab of ``Magnetic Fields`` with
``Calculate all`` or ``Calculate selected``. Each completed row holds one
internal-field result: the field at its muon site, or grouped by unique ``|B|``
(with multiplicity weights) across its symmetry equivalents when ``Include
equivalent sites`` is on (the default). A commensurate structure evaluates each
site and translation with a distinct magnetic phase (see :ref:`What a
commensurate result lists <magnetic-fields-translations>`); an incommensurate
one evaluates a field distribution per orbit group. Each group's multiplicity
weights its share in the simulation, and every member's vector field is retained
for single-crystal, applied-field and nuclear-width calculations.

While the active host has no completed local field calculations and no stored
simulations, the ``Polarisation`` tab shows an empty-state message with a
``Go to Local fields`` button. Once at least one local field calculation is
complete, the ``Polarisation`` tab enables ``New simulation…``.

Simulate the polarisation
-------------------------

1. **Open the configuration dialog.** Click ``Simulate polarisation…`` on the
   ``Local fields`` tab (pre-filling the selected completed rows, or all
   completed rows when none are selected), or switch to the ``Polarisation``
   tab and click ``New simulation…``.
2. **Stage 1 — Field sources.** Tick one or more completed field calculations
   and assign relative weights (for example the relative occupation of
   inequivalent sites); the dialog shows live normalised percentage shares. Each
   source's weight is shared equally among the equivalent sites it holds.
3. **Stage 2 — Experiment.** Choose the laboratory-frame geometry (``Zero field
   (ZF)``, ``Longitudinal field (LF)``, or ``Transverse field (TF)``), the
   scalar applied field along the beam in mT, and the sample type
   (``Polycrystal`` or ``Single crystal`` with crystal ``[uvw]`` orientation
   vectors).
4. **Stage 3 — Relaxation and window.** Toggle ``Include nuclear dipolar
   fields``, pick the dynamics model (``None (static)``, ``Phenomenological
   rates``, or ``Strong collision``), set ``End time``, and enter an optional
   simulation label (leaving it blank generates a descriptive title).
5. **Click** ``Simulate``. MuFinder runs the calculation off the GUI thread
   (with confirmed cancellation), adds the row to the ``Polarisation
   Simulations`` table on the ``Polarisation`` tab, selects it, and opens its
   non-modal results window immediately.

.. figure:: ../_generated/screenshots/mnsi_polarisation.webp
   :alt: The Polarisation results window for the four MnSi helix distributions,
         a zero-field polycrystal simulation over 16 microseconds showing the
         FactCard summary, P(t) plot, and Fourier spectrum with lines near
         12 MHz and 28 MHz.

   The four sites of the helix in :doc:`/user_guide/examples/mnsi` as a
   polycrystal in zero field in its non-modal results window. The spectrum has
   the two edges of the field distribution, at 88–90 mT and 207 mT.

Manage simulations and results
------------------------------

All simulations for the active host live in the 7-column ``Polarisation
Simulations`` table (``Label``, ``Sources``, ``Experiment``, ``Relaxation``,
``Status``, ``Parameters``, and a per-row delete ``✕`` button):

- **Open plot** (or double-click a row outside ``Label``, ``Parameters``, and
  ``✕``) opens a non-modal results window displaying a summary ``FactCard``
  (sources with normalised weights, experiment, relaxation, and automatic
  numerical parameters), conditional warning banners, and an embedded
  ``PlotFrame`` with :math:`P(t)` above and the Fourier spectrum (frequency
  along the bottom, field :math:`B = f/(\gamma_\mu/2\pi)` along the top) below.
  Oscillatory traces open zoomed to the first ~20 periods of the dominant
  oscillation with a ``Full window`` toggle to switch between zoomed and full
  views. Multiple results windows can stay open side by side for comparison and
  refresh live when a simulation is renamed, edited, or recalculated.
- **Inline label edit.** Double-click the ``Label`` cell to rename a simulation
  in place.
- **Configure…** (per-row button, context menu, or the results-window footer)
  reopens the three-stage configuration dialog in edit mode: ``Update
  simulation`` recalculates and updates the simulation in place (refreshing its
  results window), while ``Save as new`` stores a separate simulation and opens
  its results window.
- **Duplicate** (action bar or context menu) makes an instant copy of the
  selected simulation preserving its sources, settings, and computed traces.
- **Recalculate** (action bar, context menu, or results-window footer) reruns
  the selected simulations off the GUI thread against the current local fields,
  skipping any simulation whose source fields were removed and reporting the
  skipped count on the status bar.
- **Export data…** (action bar, context menu, or results-window footer) writes
  the traces and spectrum to a ``.dat`` or ``.txt`` file (see `Exported data`_).
- **Delete** (``Delete selected``, per-row ``✕``, context menu ``Delete…``, or
  ``Delete`` / ``Backspace`` in the table) asks for confirmation before removing
  the simulations and closing any open results windows for them.

A simulation that gives new traces adds a ``Polarisation simulated`` entry
under ``Magnetic Fields`` in the :doc:`/user_guide/journal`, whose ``Open in
Magnetic Fields`` button opens the ``Polarisation`` tab directly.

Settings
--------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Setting
     - Meaning
   * - ``Geometry``
     - The experiment in the laboratory frame, where the beam and any applied
       field lie along laboratory :math:`+z` and the detector always lies along
       the initial muon spin. ``Zero field (ZF)``: no applied field, spin along
       the beam (:math:`+z`). ``Longitudinal field (LF)``: applied field and
       spin along the beam (:math:`P_z`). ``Transverse field (TF)``: applied
       field along the beam, spin along laboratory :math:`+x` (:math:`P_x`).
   * - ``Applied field``
     - Scalar applied field magnitude, in mT, along the beam (laboratory
       :math:`+z`). Shown in longitudinal- and transverse-field geometries only.
       Legacy field results that already store a non-zero applied field use its
       magnitude along the beam when this field is left at 0 mT, or take the
       explicit value entered here without double-counting.
   * - ``Sample``
     - ``Polycrystal`` (default) or ``Single crystal``. In zero field the
       polycrystal average is exact. In an applied field the field's direction
       in the crystal is averaged adaptively over a Fibonacci sphere
       (300 → 600 → 1200 → 2400 → 4800 orientations until consecutive weighted
       and per-site traces agree within ``2e-3``, warning if the
       4800-orientation limit is reached without converging), and the rotation
       of the instrument about the field is averaged exactly.
   * - ``[uvw] along beam`` / ``[uvw] along spin``
     - Orientation of a single crystal relative to the laboratory frame:
       ``[uvw] along beam`` places that lattice direction along laboratory
       :math:`+z` (the beam and applied-field axis). In transverse-field
       geometry, ``[uvw] along spin`` fixes the component perpendicular to the
       beam along laboratory :math:`+x` (the initial spin axis). In zero- and
       longitudinal-field geometries the experiment is axial about the beam, so
       a perpendicular reference axis is chosen automatically. Both rows are
       hidden for a polycrystal.
   * - ``Include nuclear dipolar fields``
     - On by default. Includes the host nuclear dipolar fields at each muon
       position (all elements, natural abundance, computed once per host
       symmetry orbit and cached, with per-source polycrystal width previews in
       Stage 3) independently of the dynamics choice: in zero and longitudinal
       fields it convolves each site's internal fields with the 3D Gaussian
       nuclear dipolar field distribution (reproducing Kubo–Toyabe relaxation
       and longitudinal-field decoupling), and in transverse fields it applies
       the secular Van Vleck width along the local field direction.
   * - ``Dynamics``
     - One relaxation model: ``None (static)``, ``Phenomenological rates``
       (longitudinal rate λ\ :sub:`z` damping the non-oscillating part
       :math:`e^{-\lambda_z t}` and Gaussian width ``σ`` damping the
       oscillating part :math:`e^{-\sigma^2 t^2/2}`, in μs⁻¹), or ``Strong
       collision`` (fluctuation rate ``ν`` in μs⁻¹; see `Dynamics`_). Strong
       collisions are offered only for a polycrystal in zero field or in a
       longitudinal field and use the exact discrete recursion.
   * - ``End time``
     - The end of the time window, from zero, in μs. The number of time points
       is chosen automatically from the largest internal, applied, and nuclear
       dipolar field (oversampling the largest precession frequency by 2.5×)
       and from the active relaxation, strong-collision, or transverse-field
       secular nuclear damping rate (at least 10 steps per decay or collision
       time), between 2001 and 65 536 points. Warnings are shown only when the
       65 536-point limit leaves the largest field above Nyquist or fast
       relaxation under-resolved. Spectra subtract the baseline of the last
       10 % of the trace and zero-pad by ×4 without apodisation.

Dynamics
--------

With a strong-collision rate ν, the whole local field is redrawn from the
powder-averaged static field distribution at Poisson times, on average ν times
a microsecond, with no memory of the field before. This models fluctuations to
a random field direction across the full site-weighted distribution: the plot
shows the static average dashed and the dynamic one solid.

The scalar strong-collision equation is exact only where symmetry leaves the
measured component as the sole component that survives a redraw: a polycrystal
in zero field or in a longitudinal field. ``Strong collision`` is disabled in
every other geometry, such as a single crystal or a transverse field, where
dynamics require evolving the full spin vector.

Because every collision redraws from the powder-averaged distribution, each
event also randomises the field direction. That matches site-to-site hopping
within a grain only when the ticked sites' crystal-frame internal fields are
isotropic inside a grain, for example across a full symmetric cubic orbit.
MuFinder runs a first- and second-moment diagnostic on the crystal-frame
internal fields—checking that the site-weighted mean field
:math:`\langle \mathbf{B} \rangle = \sum_s w_s \langle \mathbf{B}_{\text{int}} \rangle_s`
vanishes relative to :math:`B_{\text{rms}}` and that the second-moment tensor
:math:`T_{ij} = \sum_s w_s \langle B_{\text{int},i} B_{\text{int},j} \rangle_s`
has equal eigenvalues—as a diagnostic rather than a proof of full directional
isotropy. When either check fails—such as collinear :math:`\pm B \parallel c`
sites, a net ferromagnetic domain, or a single helical propagation domain—a
warning notes that strong collisions here also randomise the field direction.

.. figure:: ../_generated/screenshots/mnsi_polarisation_dynamics.webp
   :alt: The Polarisation results window with the MnSi zero-field polycrystal
         simulated with a collision rate of 2 per microsecond: the dynamic
         trace relaxes toward zero over the zoomed initial window and the
         spectrum's lines broaden.

   The same simulation with ν = 2 μs⁻¹. The oscillation and the 1/3 tail both
   relax, and the lines of the spectrum broaden.

The model and its numerical methods are described in
:doc:`/api/using_mufinder`.

Stale simulations
-----------------

A simulation records which field results it used. When one of them is
recalculated on ``Local fields``, the simulation is kept and its ``Status``
reads ``Stale``; when a source calculation row is deleted, its ``Status`` reads
``Stale (missing source)``. Tooltips and results-window banners name the field
results that changed and say whether they were recalculated or removed.
``Recalculate`` brings stale simulations up to date once every field result
they use exists again; simulations with missing sources cannot be recalculated
until those fields exist again (or another source is selected in
``Configure…``). A simulation that uses a field result computed at an unrelaxed
UEP site is marked ``estimate``, with the same note as on ``Local fields``.

A simulation records which method calculated the fields it ran from. If that
was an older method (see :ref:`older-method-results`), its ``Status`` includes
``older method`` and a note names those field results. Calculating them again
on ``Local fields`` makes the status ``Stale, older method``, because the
stored traces still came from the older fields, and ``Recalculate`` then brings
it up to date.

Exported data
-------------

``Export data…`` writes a ``.dat`` or ``.txt`` file of whitespace-separated
columns. Every header line starts with ``#``. The header gives the project's
name (never its folder), the jobs the muon sites of the field results come
from, the time the file was written, then the simulation's name, its field
results and weights, every lab-frame setting, the resolved numerical parameters
(``time_points``, ``sphere_points``, ``dynamics_method``, ``subtract_baseline``,
``padding_factor``, and any legacy apodisation window), any warning and, for an
estimate or fields from an older method, the same note. A field result
recalculated or removed since the simulation ran names no job, because its saved
site may no longer be the one the simulation used. Two blocks of columns follow,
separated by a blank line, each under a title line, a ``# Columns:`` line and a
``# Units:`` line (``-`` for a dimensionless column):

- the time domain: ``t_us`` (μs), one ``P_`` column per site, ``P_average``,
  and ``P_dynamic`` when there are dynamics;
- the spectrum: ``f_MHz`` (MHz), ``B_T`` (T) and ``amplitude_per_MHz``
  (MHz⁻¹).

Read one block at a time with ``numpy.loadtxt``, since the two have different
numbers of columns.

For developers
--------------

Each simulation is a ``Result`` of type ``muon_polarisation`` whose
``data["owner"]`` is ``polarisation:`` followed by the simulation id. It holds
``title``, optional ``host_structure_id`` (scoping listings to the active host),
``settings``, ``sources`` (each with ``owner``, ``record_id`` of the
field result used, ``title``, ``weight`` and, when those fields had one,
``calculation_version``), ``result`` (the static traces and resolved numerical
parameters in ``parameters``), ``dynamic``, ``warnings`` and ``site_source``.
The spectrum is recomputed from the traces and recorded parameters. See
:mod:`mufinder.services.polarisation_simulations`.
