CASTEP parameter dialog
=======================

Every workflow that runs CASTEP sets a row's parameters in the same dialog.
A row's ``Configure…`` button opens it for that row, and ``Configure selected
parameters…`` (or ``Configure…`` in the row menu) opens it for the selected
rows. It is titled after the workflow, for example ``Configure relaxation
parameters``, or ``Inspect relaxation parameters`` when it opens read-only.

This page describes what every one of these dialogs shares. Each workflow's
page lists its own defaults and the settings it adds or locks.

.. figure:: ../_generated/screenshots/relaxation_parameter_dialog.webp
   :alt: The parameter dialog of a pristine relaxation row, with Cutoff energy
         chosen over Basis precision, K-point MP grid chosen over K-point MP
         spacing, and a changed SCF energy tolerance showing its Reset button.

   A pristine relaxation row of the CoF₂ example (:doc:`/user_guide/examples/cof2`)
   with its SCF energy tolerance changed.

What the dialog shows
---------------------

From the top:

- the rows the dialog applies to, as the table names them, with a name you
  chose in single quotes (``Included rows: 'relax_1', 'relax_2'``). For more
  than three rows it names the first three and counts the rest (``…
  'relax_3' and 27 more``), and its tooltip names them all;
- a note when no CASTEP keyword catalogue is set up, saying that only a limited
  built-in set of parameters is offered (see
  :doc:`/getting_started/castep_setup`);
- the task the workflow runs, in words (``Geometry optimisation``,
  ``Single-point energy``). The workflow sets it; its tooltip gives the value
  written to the ``.param`` file;
- ``Search``, which filters the table (see `Searching`_);
- the table of parameters, one row each;
- ``+ Add parameter`` (see `Adding and removing a parameter`_);
- ``OK`` and ``Cancel``, or ``Close`` alone when the dialog is read-only.

Every workflow starts the table with the same parameters in the same order:
``Basis precision`` and ``Cutoff energy``, ``SCF energy tolerance`` and
``K-point MP grid``. The convergence sweeps differ: the swept setting is
locked (see `Read-only and locked rows`_), the cutoff sweep shows no ``K-point
MP grid`` until you add one, and the k-point sweep chooses ``Cutoff energy``
once the project has a cutoff and until then offers ``Basis precision`` alone (see
:doc:`/user_guide/convergence_testing`). The workflow's own parameters
follow. Where the workflow leaves the spin treatment to you, ``Spin
polarised`` is always shown; at ``Unspecified`` nothing is written for it, so
CASTEP's default applies.

Some workflows add settings of their own to the dialog, such as the muon
constraint of a muon relaxation or the task-farm count of a NEB band; their
pages describe them.

A parameter row
---------------

Each row has, from left to right:

- the parameter's name, with an information button beside it. The button
  opens a window with what the keyword catalogue says about the parameter: a
  short description, its CASTEP keyword and, where they apply, its unit, its
  default and the parameters it cannot be set with;
- its value, in a control that suits it: a number with its unit, a list to
  choose from, a check box, or three numbers for a grid. Units are shown as
  ``Å``, ``Å⁻¹``, ``eV/Å`` and ``cm⁻¹``; the input files keep CASTEP's own
  spelling (``ang``, ``1/ang``, ``eV/ang``, ``cm-1``), and a field where you
  type a unit takes that spelling;
- a remove button, on a parameter you added only;
- ``Reset``, on a row you have changed only (see `Reset`_).

With the keyboard, Tab reaches each of these in turn; Space on the information
button opens it, and Enter still presses the dialog's default button (see the
keyboard notes under Application shell in :doc:`/user_guide/overview`).

Choosing between two parameters
-------------------------------

Some parameters cannot be set together: ``Basis precision`` and ``Cutoff
energy``, and ``K-point MP grid`` and ``K-point MP spacing``. When both of a
pair are in the dialog they share one row, with the two names one above the
other and a round choice button beside each. The value column shows the chosen
parameter, and only the chosen one is written. ``K-points list``, added with
``+ Add parameter``, joins the k-point row as a third choice.

A row opens on the choice its values hold: on a new relaxation row in a project
with an adopted cutoff and grid (see :ref:`adopting-project-defaults`), that is
``Cutoff energy`` and ``K-point MP grid``. A row can also open with neither
chosen; then nothing is written for the pair, and the workflow's page says what
the row writes instead. In the relaxation and UEP dialogs, choosing ``K-point
MP spacing`` fills in a spacing worked out from the project's grid (see
:doc:`/user_guide/convergence_criteria`).

Reset
-----

``Reset`` shows only on a row whose value differs from the row's default, and
puts that default back. The default is the value the row takes when you set
none:

- the value its workflow gives it. For most workflows the XC functional, the
  cutoff energy and the k-point grid are the project's (see
  :ref:`adopting-project-defaults`); some take them from the relaxation the
  row starts from instead, as their pages say;
- otherwise the keyword's own default.

On a row with two choices, ``Reset`` puts back both the choice and its value.
When the default chooses neither, ``Reset`` asks first, with ``Reset`` and
``Keep current values``, and then leaves both unchosen.

Adding and removing a parameter
-------------------------------

The table opens with the parameters the workflow shows by default and any you
have added to the row. ``+ Add parameter`` opens ``Add advanced parameters``,
which lists the other parameters the workflow allows, grouped by kind, with a
description beside each and a search box above. Tick one or more and click
``Add <N> parameters``; a parameter you have not set before starts at its default. The button is disabled when
there is nothing left to add.

A parameter you added has a remove button beside its value. Removing it takes
the row out of the dialog, so the row no longer sets it, and ``+ Add
parameter`` offers it again. The parameters the workflow shows by default
cannot be removed. Added parameters are kept with the row and shown the next
time its dialog opens.

Searching
---------

``Search`` shows only the rows whose name, CASTEP keyword, other spelling of the
keyword, description or group contains the text typed. A row with two choices
shows while either matches. The search only hides rows: a hidden row keeps its
value, and it is still checked and written. Clear the box to see every row.

Several rows at once
--------------------

A dialog opened for several rows shows the values they share. A parameter
whose value differs between them is marked ``mixed`` beside its value, and a
line at the top of the dialog says what the mark means.

- Leave a mixed parameter alone and each row keeps its own value.
- Change it, or choose between the two parameters of its row, and the new value
  applies to every row; the mark goes.
- ``Reset`` puts each row back to its own default. When the rows' defaults
  differ, the mark stays, and its tooltip says that each row goes back to its
  own default.
- Removing an added parameter removes it from every row.

A NEB band's ``Farms`` count and a Quantum Corrections site's ``Mode`` follow
the same rule when the selected rows differ: each row keeps its own setting
unless you change it here.

Read-only and locked rows
-------------------------

A row that can no longer change, such as one whose job is queued or running,
opens its dialog read-only: ``Configured…`` opens ``Inspect …`` with the row's
values. Nothing can be edited or added, and ``Close`` is the only button. A
parameter with no recorded value shows as ``Unknown``. Each
workflow's page says when its rows become read-only.

In an editable dialog, a parameter the workflow sets itself is locked: its value
is shown as text in grey, with no ``Reset``. A pristine relaxation's ``Write
cell structure`` reads ``TRUE (required for relaxed-cell outputs)``, and a
convergence sweep's swept setting reads ``Variable (set by sweep)``. A
parameter that cannot be set together with a locked one has no row.

Accepting the dialog
--------------------

``OK`` checks the values before it saves them to the row or rows. When a value
is not accepted, a message (``Invalid parameters``) lists every problem and the
dialog stays open. ``Cancel`` closes the dialog and changes nothing. The values
take effect the next time the row runs.

For pristine and muon relaxations, set ``Geometry max iterations`` to at
least 2 for the default convergence window. If your catalogue includes
``GEOM_CONVERGENCE_WIN`` and you set it, use a non-negative window and an
iteration limit at least as large. Saved values that need correction stay
visible. MuFinder checks this pair on each row selected for submission,
including rows with different settings left unchanged in a shared edit.
In ``Continue relaxation…``, a negative window or a limit below the window
prevents comparison until you correct the settings. Cancelling leaves the
row and its input files unchanged.

Continuing a relaxation
-----------------------

``Continue relaxation…`` in a relaxation's row menu opens this dialog with the
values the run used, titled ``Continue relaxation``. Below the parameters,
lines say whether the run's checkpoint was found and where the job will run,
and a ``Parameter changes`` table lists what continuing will write
differently. When the checkpoint was found, only the settings a continuation
applies can be changed: the others are locked and ``+ Add parameter`` does not
offer them. ``Reset`` puts
a setting back to the run's value, and ``Continue`` takes the place of ``OK``.
See :ref:`continue-relaxation`.
