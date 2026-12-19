Setting up CASTEP
=================

MuFinder drives a CASTEP installation you supply; it does not include CASTEP
or MPI. ``Setup > CASTEP`` is where you tell MuFinder about it. The dialog has
two jobs: installing the *keyword catalogue* that tells MuFinder which keywords
your CASTEP version understands, which every installation needs, and, only if
you run calculations on this computer, recording the local CASTEP executable
and MPI launcher. Cluster runs are configured separately under
``Setup > HPC clusters`` (see :doc:`/getting_started/running_jobs`).

Before you start
----------------

- **A CASTEP installation.** Either a CASTEP executable on this computer, or an
  HPC cluster profile that already has CASTEP set up, or a
  ``castep_keywords.json`` file you already have.
- **For local runs, an MPI launcher.** CASTEP binaries built with MPI (such as
  ``castep.mpi``) need ``mpirun`` to start properly. See `Local executable and
  MPI launcher`_.
- **For cluster generation, a working cluster profile.** Set it up first in
  ``Setup > HPC clusters``; MuFinder may ask for your cluster credentials when
  you generate.

The dialog
----------

.. figure:: ../_generated/screenshots/castep_setup_dialog.webp
   :alt: The Setup > CASTEP dialog: the optional local CASTEP paths at the top,
         then the keyword catalogue with a warning that none is loaded and the
         controls to generate one or use an existing file.

   ``Setup > CASTEP`` before a keyword catalogue is installed.

Everything in the dialog applies at once: a path is saved as soon as you finish
editing it, and a catalogue is installed as soon as it is generated or imported.
The dialog has only ``Close``.

Local executable and MPI launcher
---------------------------------

The top group, ``CASTEP on this computer (optional)``, holds two paths. They
are used only for calculations run on this computer and for generating the
catalogue from ``This computer``; cluster jobs and cluster generation never use
them, so skip this group if you only run on clusters.

- ``CASTEP executable``: type the path or click ``Browse…``.
- ``MPI launcher``: type the path, click ``Browse…``, or click ``Auto-detect``
  to search for ``mpirun`` on this computer.

Each path is saved when you leave the field, pick a file with ``Browse…``, or
click ``Auto-detect``. The MPI launcher is checked then: if the path does not
point to an executable file, a warning under the field says it was not saved,
and the previous launcher stays in use. Clear the field to save no launcher.
Closing the dialog also saves what you typed; when that is what brings up the
warning, the dialog stays open so you see it, and closing it again keeps the
previous launcher.

The launcher matters for two reasons. MPI-built binaries such as
``castep.mpi`` hang when asked for their keyword help directly, so local
catalogue generation wraps CASTEP in ``mpirun -np 1`` when a launcher is set;
without it, progress stalls at 0%. And multi-core local runs need a configured
or discovered ``mpirun``: without one, cores per job are limited to 1.

Installing a keyword catalogue
------------------------------

The status line in ``Keyword catalogue`` shows the CASTEP version and the
counts of cell and param keywords for an installed catalogue. Hover over the
line for the file's location or click ``Show file`` to open its folder in the file
manager. Without a catalogue, a warning says MuFinder is using its limited
built-in keyword set, and ``Show file`` is unavailable. A configured catalogue
that was skipped is reported the same way, with the reason.

There are two ways to install one. Both end the same way: MuFinder checks the
file, keeps its own copy, and uses it straight away.

Generating the catalogue
~~~~~~~~~~~~~~~~~~~~~~~~

1. **Choose the target.** In ``Generate from``, pick ``This computer`` or a
   cluster. A cluster that is set up is preselected when no local CASTEP
   executable is configured. The line under the controls says which settings
   the target will use.
2. **For a cluster, choose how to run it.** The ``using`` selector offers
   ``Scheduler job (recommended)`` and ``Login node``. The scheduler job is the
   safe choice where running CASTEP on a login node is forbidden or
   discouraged; the login node is quicker where it is permitted. Your choice is
   remembered for that cluster.
3. **Start it.** Click ``Generate``. A progress line and bar appear and follow
   the run, and ``Cancel`` stops it. A local run takes a minute or two; a
   scheduler job takes a few minutes plus any time in the queue; a login-node
   run takes a minute or two.
4. **Check the result.** When generation finishes the status line updates with
   the CASTEP version and the number of keywords found, and the progress line
   keeps the last result. A failed run says so and offers ``Details`` with the
   full log.

A local run uses the CASTEP executable and MPI launcher set above; it does not
start while the launcher field holds a path that was not saved. A cluster run
uses that cluster's own settings from ``Setup > HPC clusters`` rather than the
local paths. Generation always works in a scratch folder first, so a failed or
partial run never replaces a working catalogue. Closing the dialog during a run
cancels the run first; close it again once the cancellation has finished.

Importing a file
~~~~~~~~~~~~~~~~

Click ``Use existing file…`` and choose a ``castep_keywords.json`` you already
have, for example one generated on another machine. MuFinder checks that it is
a usable catalogue; if not, it says why and leaves the catalogue in use untouched.

The installed copy does not track later changes to the original file. After a
CASTEP upgrade, generate or import again.

When you close the dialog after changing anything, the status bar says
``CASTEP setup saved``.

What the status bar shows
-------------------------

A permanent indicator in the status bar shows the keyword catalogue in use:
``CASTEP keywords: <version>`` for an installed catalogue, or ``CASTEP
keywords: limited built-in set`` with a warning icon when none is loaded. The
warning icon also flags a configured catalogue that was skipped. Click it to open ``Setup > CASTEP``;
hover it for the catalogue's path and counts.

Without a catalogue
-------------------

The catalogue is generated from your own CASTEP, so MuFinder does not include
one. Running without a catalogue is allowed, never blocked, but MuFinder makes it
visible. Until one is installed, MuFinder uses a small built-in keyword set:

- Parameter dialogs offer only that subset of CASTEP parameters, and say so.
- A ``.cell`` file read for its settings, such as a job's input, fails to load
  when it carries a keyword outside that subset. Relaxed structures still load:
  only their geometry is read from ``-out.cell``, so a keyword CASTEP echoes
  there, such as ``QUANTISATION_AXIS`` after a Hubbard U calculation, is
  skipped (see :doc:`/castep/cell_syntax`).
- Recovering parameters from imported relaxations is less complete (see
  :doc:`/user_guide/relaxation_import`).

MuFinder says so in three places, each briefly. When a configured catalogue was
skipped, each also gives the reason.

- At startup, a prompt headed ``No CASTEP keyword catalogue`` says that some
  parameters are hidden, that some results may not load, and that setting the
  catalogue up takes a minute or two. It offers ``Open Setup > CASTEP…`` or ``Not
  now``; tick ``Don't show this again`` to stop it appearing at later
  launches.
- Before a local or cluster submission, a ``No CASTEP keyword catalogue``
  question says that some of the jobs' results may not load and that setting
  the catalogue up first takes a minute or two. It offers ``Open CASTEP
  setup…``, ``Submit anyway`` or ``Cancel``. ``Submit anyway`` silences it for
  the rest of the session.
- The status-bar indicator's tooltip says that some parameters are hidden and
  some results may not load (see `What the status bar shows`_).

Limitations
-----------

- A catalogue is generated for one CASTEP version; generate or import again
  after upgrading CASTEP.
- Generation needs CASTEP to be runnable: a local executable (with a launcher
  for MPI builds), or a cluster whose scheduler or login node can run it.

For developers
--------------

The order in which MuFinder looks for a catalogue (including the
``MUFINDER_CASTEP_KEYWORDS_JSON`` environment variable, which overrides a
catalogue installed here), the validation rules, and how cluster generation works
are described in :doc:`/castep_keyword_catalog`.
