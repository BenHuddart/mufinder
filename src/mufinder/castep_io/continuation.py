"""Which input changes a job continued from its CASTEP checkpoint applies.

A job continued from its checkpoint (``CONTINUATION : DEFAULT`` with a
``{seed}.check`` in its folder) takes some settings from its new ``.cell`` and
``.param`` and keeps others from the checkpoint, mostly without saying so.
Runs of CASTEP 26.11 on a small cell showed which: the cutoff, the k-points,
the functional, charge and spin, the pseudopotentials, the structure and
several more keep the checkpoint's values; the settings below are applied.

:func:`settings_kept_from_checkpoint` compares the inputs a run used with the
inputs a continuation would write, and names every difference the
continuation would not apply. The lists hold what is known to apply, so a
setting nobody has tried is never taken to apply. A setting left out of the
new inputs does not return to CASTEP's default: the checkpoint's value stays,
so a removed setting is never applied either.
"""

from __future__ import annotations

from mufinder.castep_io.gui_metadata import exclusive_partner_names
from mufinder.castep_io.input_diff import (
    JobInputTexts,
    diff_job_inputs,
    geometry_differences,
    split_input_sections,
)
from mufinder.castep_io.param_parser import canonical_enum_value
from mufinder.castep_io.schema import get_keyword_spec

#: The settings of the SCF a continuation applies, in both kinds of job.
_SCF_SETTINGS = frozenset(
    {"max_scf_cycles", "mixing_scheme", "mix_charge_amp", "mix_history_length"}
)

#: What a continued geometry optimisation (a pristine or muon relaxation)
#: applies when its value is given in the new inputs.
RELAXATION_CONTINUATION_SETTINGS = _SCF_SETTINGS | frozenset(
    {
        "metals_method",
        "smearing_width",
        "smearing_scheme",
        "elec_energy_tol",
        "geom_max_iter",
        "geom_force_tol",
        "geom_energy_tol",
        "geom_disp_tol",
        "geom_stress_tol",
        "geom_method",
        "geom_frequency_est",
        "fix_all_cell",
        "ionic_constraints",
    }
)

#: What a continued phonon calculation applies. Others apply or not depending
#: on how far the run got (a dispersion correction, the pseudopotentials), or
#: were not settled at every stage, so they are not listed.
PHONON_CONTINUATION_SETTINGS = _SCF_SETTINGS

#: The settings a continuation applies, by the run's ``TASK``. A task not
#: listed applies none.
CONTINUATION_SETTINGS_BY_TASK: dict[str, frozenset[str]] = {
    "GEOMETRYOPTIMIZATION": RELAXATION_CONTINUATION_SETTINGS,
    "PHONON": PHONON_CONTINUATION_SETTINGS,
}

#: The user's words for the settings most likely to differ, by canonical
#: keyword name. Any other keyword is named by its catalog label.
_SETTING_NAMES: dict[str, str] = {
    "cut_off_energy": "cutoff energy",
    "basis_precision": "basis precision",
    "kpoint_mp_grid": "k-point grid",
    "kpoint_mp_spacing": "k-point spacing",
    "kpoint_mp_offset": "k-point offset",
    "xc_functional": "functional",
    "charge": "charge",
    "spin": "spin",
    "spin_polarized": "spin polarisation",
    "fix_occupancy": "fixed occupancy",
    "grid_scale": "grid scale",
    "fine_grid_scale": "fine grid scale",
    "nextra_bands": "extra bands",
    "perc_extra_bands": "extra bands",
    "species_pot": "pseudopotentials",
    "species_mass": "species masses",
    "species_gamma": "species gyromagnetic ratios",
    "symmetry_generate": "symmetry",
    "hubbard_u": "Hubbard U",
    "sedc_apply": "dispersion correction",
    "sedc_scheme": "dispersion correction",
    "num_farms": "task farms",
    "task": "task",
    "max_scf_cycles": "maximum SCF cycles",
    "elec_energy_tol": "SCF energy tolerance",
    "metals_method": "metals method",
    "mixing_scheme": "mixing scheme",
    "mix_charge_amp": "charge mixing amplitude",
    "mix_history_length": "mixing history length",
    "smearing_width": "smearing width",
    "smearing_scheme": "smearing scheme",
    "geom_max_iter": "maximum geometry iterations",
    "fix_all_cell": "cell constraint",
    "ionic_constraints": "ionic constraints",
    "fix_com": "centre-of-mass constraint",
}

_GEOMETRY_NAMES = {
    "lattice": "lattice",
    "positions": "atomic positions",
    "spins": "initial spins",
}


def setting_name(file: str, keyword: str) -> str:
    """Return the user's name for a keyword: ``cut_off_energy`` is ``cutoff energy``.

    A keyword without a name of its own takes its catalog label in lower case,
    keeping abbreviations such as ``SCF`` (``Max SCF Cycles`` is ``max SCF
    cycles``), or else its name with spaces for underscores.
    """

    name = keyword.strip().lower()
    known = _SETTING_NAMES.get(name)
    if known is not None:
        return known
    spec = get_keyword_spec(file, name)
    label = (spec.label or "").strip() if spec is not None else ""
    if not label:
        return name.replace("_", " ")
    return " ".join(word if word.isupper() else word.lower() for word in label.split())


def continuation_settings(inputs: JobInputTexts) -> frozenset[str]:
    """Return the settings a continuation of the run with ``inputs`` applies, by its ``TASK``."""

    raw = split_input_sections(inputs.param, "param").scalars.get("task", "")
    task = canonical_enum_value("task", raw, get_keyword_spec("param", "task")).upper()
    return CONTINUATION_SETTINGS_BY_TASK.get(task, frozenset())


def settings_kept_from_checkpoint(old: JobInputTexts, new: JobInputTexts) -> tuple[str, ...]:
    """Return the differences between ``old`` and ``new`` that a continuation would not apply.

    ``old`` are the inputs the run used and ``new`` the inputs continuing it
    would write. Each difference is named in the user's words (see
    :func:`setting_name`), once, in the order of the files: ``.cell`` before
    ``.param``, then the structure. Empty when continuing applies every
    difference: each is a setting :func:`continuation_settings` lists, with a
    value in ``new``.

    Values compare as CASTEP reads them (:func:`~mufinder.castep_io.input_diff.diff_job_inputs`),
    so formatting, keyword aliases, units and order are never differences. When
    one keyword of an either-or pair replaces the other (a k-point spacing for
    a grid), the one now chosen names the change.
    """

    applied = continuation_settings(old)
    changes = diff_job_inputs(old, new)
    added = {change.keyword.lower() for change in changes if change.change == "Added"}
    names: list[str] = []
    for change in changes:
        keyword = change.keyword.lower()
        if keyword in applied and change.change != "Removed":
            continue
        if change.change == "Removed" and _replaced_by_partner(change.file, keyword, added):
            continue
        names.append(setting_name(change.file, keyword))
    parts = geometry_differences(old.cell, new.cell)
    names.extend(
        _GEOMETRY_NAMES[part] for part in ("lattice", "positions", "spins") if part in parts
    )
    return tuple(dict.fromkeys(names))


def inputs_differ(old: JobInputTexts, new: JobInputTexts) -> bool:
    """Return whether ``new`` differs from ``old`` in any value or in the structure."""

    return bool(diff_job_inputs(old, new)) or bool(geometry_differences(old.cell, new.cell))


def _replaced_by_partner(file: str, keyword: str, added: set[str]) -> bool:
    spec = get_keyword_spec(file, keyword)
    return spec is not None and any(name in added for name in exclusive_partner_names(spec))


__all__ = [
    "CONTINUATION_SETTINGS_BY_TASK",
    "PHONON_CONTINUATION_SETTINGS",
    "RELAXATION_CONTINUATION_SETTINGS",
    "continuation_settings",
    "inputs_differ",
    "setting_name",
    "settings_kept_from_checkpoint",
]
