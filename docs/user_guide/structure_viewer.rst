Structure Viewer
================

Every 3D view of a structure in MuFinder is the same viewer: the
:doc:`/user_guide/host_structure` panel, the :doc:`/user_guide/supercells`
preview, the ``Preview muon sites`` view of :doc:`/user_guide/site_generation`,
the :doc:`/user_guide/uep_workflow` analysis window, the
:doc:`/user_guide/structural_relaxation_analysis` workspaces and dialogs, the
muon-sites summary, the phonon modes of :doc:`/user_guide/quantum_corrections`,
the Magnetic Structure Builder of :doc:`/user_guide/magnetic_fields`, and the
selected path of :doc:`/user_guide/energy_barriers`. This page
describes its controls and what it draws; each workflow page describes only what
that workflow adds to it and links here.

.. figure:: ../_generated/screenshots/fe_host_structure.webp
   :alt: The Host Structure page with bcc Fe loaded: the viewer on the right
         shows the cell looking along a, with parallel spin arrows on both
         atoms, the Cell, Bonds and Spins buttons, the a, b, c and Reset view
         buttons, the help icon and the camera button above it, and the axis triad at its bottom
         left.

   The viewer on the ``Host Structure`` panel with the bcc Fe host of
   :doc:`/user_guide/examples/fe`, looking along a with ``Spins`` on.

The controls
------------

The controls sit in one row above the view. ``Cell``, ``Bonds`` and ``Spins``
are on/off buttons, tinted while they are on:

- ``Cell`` shows the unit-cell outline. It is on by default.
- ``Bonds`` shows bonds between neighbouring atoms (see `What the viewer
  draws`_). It is off by default.
- ``Spins`` shows the spin arrows (see `Spins`_).
- ``a``, ``b`` and ``c`` turn the camera to look along that lattice
  vector (their accessible names are ``Look Along a``, ``Look Along b`` and
  ``Look Along c``). In a non-orthogonal cell they follow the lattice vectors,
  not the Cartesian axes.
- ``Reset view`` returns to the default oblique orientation and zoom.
- The ``?`` icon after them lists the mouse actions: hover over it, or
  click it to keep the list open. A page's own controls sit before it.
- The camera button, in the right-hand corner of the row, opens
  :doc:`/user_guide/photo_mode` on the structure shown. It is disabled while
  there is no structure.

The mouse actions are:

- left-click an atom to select it;
- ``Shift``-click an atom to add it to the selection or remove it;
- left-click empty space to clear the selection;
- right-drag to rotate, middle-drag to pan, and scroll to zoom.

A drag does not change the selection. The camera stays where you left it when
the viewer redraws because a toggle, a spin, a selection, a slice plane, a
marker or an isosurface changed, and when a page moves the same atoms, as the
NEB inspector does when it steps through the images of a band and the phonon
view does when it animates a mode. Loading a different structure returns the
view to the default orientation, clears the selection, and turns ``Spins`` on
or off to match the new structure's spins. Changing the size of the previewed
cell, in the Supercell Editor or with the ``Preview cells (a × b × c)`` boxes of
the magnetic structure builder, keeps the viewing angle, frames the whole new
cell and clears the selection.

The selection
~~~~~~~~~~~~~

The status line under the view says ``Click an atom to select it`` while nothing
is selected, and is blank while there is no structure. With a selection it
describes it. One selected atom shows its
number and species label (including any suffix, such as ``H:mu``), its
fractional position ``f`` and its Cartesian position ``r`` in Å
(``Selected atom: #2 Co | f=(…) | r=(…) Å``). Several selected atoms
show their count and the first four (``Selected atoms: 6 | #1 Co, #2 Co, …``),
with ``+N more`` for the rest. A line too long for the viewer's width ends in
an ellipsis, with the full text in its tooltip. Selected atoms are highlighted
in the accent colour. On the ``Host Structure`` panel the atom table and the
viewer share the selection.

What the viewer draws
---------------------

The projection is orthographic, so lengths along the screen are true whatever
their depth. Fitting the view accounts for the full atom spheres, not just
their centres, so atoms at the edges are not clipped.

- **Atoms** are spheres in the Jmol element colours, sized from their covalent
  radii. A muon is a small pink sphere. The spheres are drawn with less detail
  as the structure grows: 60 segments round each sphere up to 24 atoms, 40 up
  to 96, 28 up to 384, 20 up to 1,536 and 16 beyond, so that a large supercell
  draws quickly and in less memory while each atom, smaller on screen, still
  looks round. The selection highlight has the detail of the atoms it wraps,
  or the detail for the number of selected atoms when slice planes hide some
  of them and more atoms are selected than drawn;
  sphere point overlays, such as candidate muon sites, have the atoms' detail,
  or the detail for their number of points, all sphere overlays counted
  together, when there are more points than atoms. Diamond point overlays, such
  as transition-state markers, use fixed eight-face octahedral geometry and do
  not affect sphere detail.
- **The cell** is drawn as one outline of the twelve cell edges.
- **Bonds** join two atoms when their distance is less than the sum of their
  covalent radii, each scaled by 1.15. Each half of a bond takes the colour of
  the atom at its end, and a bond runs from one atom's surface to the other's.
  Bonds join atoms where the structure places them: a bond to an atom's periodic
  image in the next cell is not drawn. A bond therefore crosses a cell face only
  where the structure places an atom outside the cell, as the images of a finished
  band on :doc:`/user_guide/energy_barriers` can. ``Clip`` on that page is the
  exception: bonds are then drawn only between atoms kept near the hop, but to
  the periodic images kept there too.
- **The axis triad** in the bottom-left corner of the view shows the directions
  of ``a``, ``b`` and ``c`` and turns with the camera.

The viewer draws the atoms the structure lists and does not repeat them into
neighbouring cells; a page that previews several cells, such as the supercell
preview or the magnetic structure preview, hands the viewer the repeated
structure. With ``Clip`` on, :doc:`/user_guide/energy_barriers` also draws the
periodic images near the hop, outside the cell outline where the hop is close to
a cell face.

Spins
~~~~~

Each atom with a non-zero spin or moment carries a 3D arrow, a shaft and a cone
centred on the atom. A scalar spin (in ``ħ/2``, as on the ``Host Structure``
panel) points along the Cartesian ``z`` axis, up for a positive spin and down
for a negative one; a moment vector, such as those the Magnetic Structure
Builder previews, points along the moment. The arrow is blue when its ``z``
component is positive or zero and red when it is negative, and it is longer for
a larger moment and on a larger atom.

``Spins`` turns on by itself when a structure is loaded with any non-zero spin,
or when a spin is edited to a non-zero value, and is off when a structure with
no spins is loaded. Editing the spins back to zero leaves it as it is. While
spins are shown the atoms are drawn half transparent, so the arrows inside
them stay visible. Bonds are always slightly translucent, and more so while
spins are shown.

Overlays added by the workflows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some pages draw more than the structure. The camera and the selection stay in
place when an overlay changes.

- **Point markers** show candidate, clustered or relaxed muon positions in
  :doc:`/user_guide/site_generation`, the :doc:`/user_guide/uep_workflow`
  windows and :doc:`/user_guide/structural_relaxation_analysis`, and the start
  and end sites of a hop in the selected path of
  :doc:`/user_guide/energy_barriers`.
- **Isosurfaces and slice planes** show the unperturbed electrostatic
  potential on the ``Potential`` tab of the UEP analysis
  window. ``Hide atoms in front of planes`` there hides the atoms (and
  their bonds and spin arrows) on the camera side of every slice plane. See
  :doc:`/user_guide/uep_workflow`.
- **Arrows** show the atomic displacements of a phonon mode in
  :doc:`/user_guide/quantum_corrections`, and the hop from the start site to the
  end site in the selected path of :doc:`/user_guide/energy_barriers`.

Theme
-----

The viewer's background, cell outline, selection highlight, default isosurface
colour and axis triad follow the light or dark application palette, and change with
it when you switch themes. The atom and spin colours stay the same in both
themes.

Width
-----

The controls fit narrow panes. They share one line when there is room and wrap
onto more when there is not. The compact form on the :doc:`/user_guide/project_home`
and :doc:`/user_guide/energy_barriers` pages has no status line. The viewer needs about 300 px of width, so a plot beside it
in an analysis dialog keeps the width it needs. A page can ask for more: the
``Host Structure`` panel keeps its viewer at least 380 px wide.

Limitations
-----------

- The projection is orthographic only; there is no perspective view.
- Except with ``Clip`` on :doc:`/user_guide/energy_barriers`, atoms are not
  repeated into neighbouring cells and bonds to their periodic images are not
  drawn (see `What the viewer draws`_).

For developers
--------------

The viewer is ``mufinder.app.atomic_structure_viewer.AtomicStructureViewer``,
built on the PyVista/VTK and ``pyvistaqt`` stack. It creates its render window
on first show and draws each change with one render; see "One render per
structure-viewer change" in :doc:`/architecture`.
