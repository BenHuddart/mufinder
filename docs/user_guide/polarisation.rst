Polarisation
============

The ``Polarisation`` page turns the local fields of :doc:`magnetic_fields` into
what a μSR experiment measures: the muon-spin polarisation :math:`P(t)` and its
Fourier spectrum. A simulation can combine the field results of any completed
calculation rows on ``Magnetic Fields``, each weighted, so a signal from
several inequivalent muon sites is one simulation. Every simulation is kept
in the project.

Before you start
----------------

Calculate fields on the ``Magnetic Fields`` page with ``Calculate all`` or
``Calculate selected``. Each completed row holds one internal-field result:
the field at its muon site, or grouped by unique ``|B|`` (with multiplicity
weights) across its symmetry equivalents when ``Include equivalent sites`` is
on (the default). A commensurate structure evaluates each site and translation
with a distinct magnetic phase (see :ref:`What a commensurate result lists
<magnetic-fields-translations>`); an incommensurate one evaluates a field
distribution per orbit group. Each group's multiplicity weights its share in the
simulation, and every member's vector field is retained for single-crystal,
applied-field and nuclear-width calculations.

Simulate the polarisation
-------------------------

1. **Open the page.** Click ``Polarisation →`` on the ``Magnetic Fields`` page,
   which opens ``Polarisation`` with the selected completed rows ticked (or all
   completed rows when none are selected), or select ``Polarisation`` in the
   project navigator.
2. **Choose the field results.** The ``Field Results`` table lists each stored
   result with its applied field. Tick the ones to simulate together and give
   each a weight, for example the relative occupation of two inequivalent sites.
   A result's weight is shared equally among the equivalent sites it holds.
3. **Set the geometry and sample** (see `Settings`_).
4. **Click** ``Add simulation``. The simulation is added to the ``Simulations``
   table and drawn: :math:`P(t)` of each site and their weighted average above,
   and the spectrum of the average below, with the frequency along the bottom
   and the field :math:`B = f/(\gamma_\mu/2\pi)` along the top.

.. figure:: ../_generated/screenshots/mnsi_polarisation.webp
   :alt: The Polarisation page with the four MnSi helix distributions ticked, a
         zero-field polycrystal simulation over 16 microseconds and its
         spectrum, with lines near 12 MHz and 28 MHz.

   The four sites of the helix in :doc:`/user_guide/examples/mnsi` as a
   polycrystal in zero field. The spectrum has the two edges of the
   field distribution, at 88–90 mT and 207 mT.

Selecting a simulation in the table draws it and loads its settings and field
results into the form. ``Recalculate`` runs the selected simulation again with
the form's settings and the current fields; ``Add simulation`` keeps it and adds
another. ``Delete…``, or Delete or Backspace in the table, deletes the
selected simulation after asking. ``Export data…`` writes it to a text file
(see `Exported data`_). A long calculation shows a busy dialog that can cancel
it.

A simulation that gives new traces adds a ``Polarisation simulated`` entry to the
:doc:`/user_guide/journal`.

Settings
--------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Setting
     - Meaning
   * - ``Geometry``
     - ``Zero field``: the initial polarisation and the detector are the
       directions given, in the laboratory frame; the detector is along the
       spin unless ``Along the spin`` is unticked. ``Longitudinal field``: spin
       and detector along the applied field (:math:`P_z`). ``Transverse field``:
       spin and detector across the applied field (:math:`P_x`). The zero-field
       geometry needs field results without an applied field; the other two need
       one.
   * - ``Crystal [uvw] along z`` / ``along x``
     - The orientation of a single crystal: the lattice direction along the
       laboratory :math:`z` axis (the beam) and the one along :math:`x`, made
       perpendicular to the first. The defaults, ``[001]`` and ``[100]``, keep
       the crystal's Cartesian frame for a cell with ``a`` along :math:`x` and
       ``c`` along :math:`z`.
   * - ``Applied field`` / ``Add applied field (T)``
     - Magnetic Fields calculates internal fields only, so an external applied
       field in tesla, in the crystal frame, is added here for longitudinal- or
       transverse-field simulations. Legacy saved field results that carry a
       non-zero applied field use that field directly; results with different
       applied fields cannot be simulated together.
   * - ``Sample``
     - ``Single crystal`` or ``Polycrystal``. In zero field the polycrystal
       average is exact. In an applied field the field's direction in the
       crystal runs over ``Sphere points`` orientations, and the rotation of
       the instrument about the field is averaged exactly.
   * - λ\ :sub:`z`
     - A rate, in μs⁻¹, damping the non-oscillating part
       :math:`e^{-\lambda_z t}`.
   * - ``σ``
     - A Gaussian width, in μs⁻¹, damping the oscillating part
       :math:`e^{-\sigma^2 t^2/2}`. ``From nuclear widths`` instead sums the
       nuclear dipolar widths of the host at each muon position (all elements,
       natural abundance) and damps each field with the transverse-field width
       along it.
   * - ``End time`` / ``Points``
     - The time grid, from zero. A warning is shown when the largest field
       precesses faster than the grid resolves.
   * - ``Collision rate ν``
     - Strong-collision dynamics (see `Dynamics`_); 0 is static. Offered for a
       polycrystal in zero field with the detector along the spin, and for a
       polycrystal in a longitudinal field. ``Exact recursion`` is the default;
       ``FFT`` suits very long grids.
   * - ``Spectrum``
     - ``Subtract baseline`` removes the mean of the last 10 % of the trace;
       ``Apodisation`` multiplies it by a Gaussian window of time σ and an
       exponential window of time λ, each when given; ``Zero padding``
       lengthens it before the transform.

Dynamics
--------

With a collision rate ν the whole local field is redrawn from the static field
distribution at random times, on average ν times a microsecond, without memory
of the field before. This strong-collision model describes a muon hopping
between sites and fast fluctuations of the moments. A hop redraws from every
site, so the dynamics act on the weighted average: the plot shows the static
average dashed and the dynamic one solid.

The model is applied to the measured trace alone, which is exact only where
symmetry makes that trace the one component of the spin that survives a new
field: a polycrystal in zero field, measured along the spin, and a polycrystal
in a longitudinal field. ``Collision rate ν`` is greyed out in every other
geometry, such as a single crystal or a transverse field, where the dynamics
would need the whole spin evolution.

.. figure:: ../_generated/screenshots/mnsi_polarisation_dynamics.webp
   :alt: The Polarisation page with the MnSi zero-field polycrystal simulated
         with a collision rate of 2 per microsecond: the dynamic trace relaxes
         to zero within about 3 microseconds and the spectrum's lines broaden.

   The same simulation with ν = 2 μs⁻¹. The oscillation and the 1/3 tail both
   relax, and the lines of the spectrum broaden.

The model and its numerical methods are described in
:doc:`/api/using_mufinder`.

Stale simulations
-----------------

A simulation records which field results it used. When one of them is
recalculated on its page, or its workspace is deleted, the simulation is kept
and its ``Status`` reads ``Stale``; a note names the field results that
changed and says whether they were recalculated or removed. ``Recalculate``
brings it up to date once every field result it uses exists again; until then
the notes say it cannot be recalculated. A simulation that uses a field result computed at an unrelaxed
UEP site is marked ``estimate``, with the same note as on the Magnetic Fields
page.

A simulation records which method calculated the fields it ran from. If that
was an older method (see :ref:`older-method-results`), its ``Status`` includes
``older method`` and a note names those field results. Calculating them again on
their page makes the status ``Stale, older method``, because the stored traces
still came from the older fields, and ``Recalculate`` then brings it up to date.

Exported data
-------------

``Export data…`` writes a ``.dat`` or ``.txt`` file of whitespace-separated
columns. Every header line starts with ``#``. The header gives the project's
name (never its folder), the jobs the muon sites of the field results come
from, the time the file was written, then the simulation's name, its field
results and weights, every setting, any warning and, for an estimate or fields
from an older method, the same note. A field result recalculated or removed
since the simulation ran names no job, because its saved site may no longer be
the one the simulation used. Two blocks of columns follow, separated by a
blank line, each under a title line, a ``# Columns:`` line and a ``# Units:``
line (``-`` for a dimensionless column):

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
``title``, ``settings``, ``sources`` (each with ``owner``, ``record_id`` of the
field result used, ``title``, ``weight`` and, when those fields had one,
``calculation_version``), ``result`` (the static traces),
``dynamic``, ``warnings`` and ``site_source``. The spectrum is recomputed from
the traces. The page's form is saved in the UI state under
``polarisation_form``. See :mod:`mufinder.services.polarisation_simulations`.
