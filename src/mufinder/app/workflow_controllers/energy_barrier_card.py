"""What the Energy Barriers step card says about one hop, built from the hop's projection.

:func:`hop_card_model` turns an
:class:`~mufinder.services.energy_barrier_hops.EnergyBarrierHopProjection` into
the :class:`~mufinder.app.energy_barriers_hop_card.HopCardModel` the card shows.
It reads only: the wording claims no more than the records show. A direct energy
difference from a linked transition state does not show that the saddle joins
the two sites, a muon-only Hessian says nothing about the host's own modes, an
endpoint's Hessian reads as a minimum only in the scope it was computed in, and
a band's highest sampled image is not a located saddle.

Every line comes from the projection, which takes each calculation from the
page that owns it: the saddle's relaxation from ``Muon Sites > Relaxations``,
the muon Hessians from ``Quantum Corrections`` and the band from the hop's own
NEB job. The one thing the controller passes besides is the status the hop's
row shows, which today's run, cancel and inspect buttons follow as the row menu
does. :func:`relaxation_status_text` words a relaxation for the card and for the
Choose transition state window's saved table alike.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from mufinder.app.energy_barriers_hop_card import (
    HESSIAN_LINE_ROLES,
    HopCardAction,
    HopCardLine,
    HopCardModel,
    hessian_action_id,
    hessian_action_name,
)
from mufinder.app.workflow_table_utils import (
    format_energy_mev,
    row_status_can_cancel,
    row_status_can_inspect,
    row_status_can_run,
    workflow_row_is_locked,
)
from mufinder.domain.charge_states import muon_charge_state_label
from mufinder.domain.constants import MEV_PER_EV
from mufinder.domain.enums import JobStatus
from mufinder.app.transition_state_explorer_widget import CatalogueSiteNote
from mufinder.domain.text import format_whole_mev, listed, plural
from mufinder.services.energy_barrier_hops import (
    CatalogueSiteReadout,
    EnergyBarrierHopProjection,
    HopBarrierEnergies,
)
from mufinder.services.job_monitoring import OwnerDisposition
from mufinder.services.muon_hessians import HessianRole, MuonHessianLine, MuonHessianSubmission
from mufinder.services.quantum_results import (
    PHONON_SCOPE_FULL_CELL,
    PHONON_SCOPE_MUON_ONLY,
    WARNING_MARK,
    HessianSaddleVerdict,
    HessianVerdictKind,
)
from mufinder.services.site_relaxations import (
    RelaxationSettingDifference,
    SiteRelaxationLine,
    relaxation_quantity,
    supercell_matrix_label,
)
from mufinder.services.source_candidates import PhononZpeSource

#: The Candidate line of an unlinked hop.
AUTO_CANDIDATE_TEXT = "Auto (no saddle linked)"
#: The NEB seed of an unlinked hop.
AUTO_SEED_TEXT = "Auto (IDPP)"
#: The Result line's status while a direct energy difference is shown.
DIRECT_RESULT_TEXT = "Direct energy difference; connection unverified"
#: The heading of a finished band's energies.
HIGHEST_IMAGE_TEXT = "Highest sampled image"
#: The Seed line when the NEB starts from the linked transition state.
LINKED_SEED_TEXT = "Linked saddle"
#: The Seed line of a band whose hop is gone and that recorded no seed.
SEED_NOT_RECORDED_TEXT = "Not recorded"
#: The card's wording of a muon-only Hessian with one imaginary mode.
MUON_ONLY_FIRST_ORDER_TEXT = "One unstable mode with the host fixed"
#: The card's wording of a full-cell Hessian with one imaginary mode.
FULL_CELL_FIRST_ORDER_TEXT = "One unstable mode in the full cell"
#: A Hessian at a geometry not shown to be stationary: its modes are a pre-screen.
PRE_SCREEN_TEXT = "Pre-screen"
#: The card's wording of an endpoint's muon-only Hessian with no unstable mode.
MUON_ONLY_MINIMUM_TEXT = "Minimum with the host fixed"
#: The card's wording of an endpoint's full-cell Hessian with no unstable mode.
FULL_CELL_MINIMUM_TEXT = "Minimum in the full cell"
#: A Hessian or relaxation the owner has no row or job for.
NOT_RUN_TEXT = "not run"
#: A relaxation with no Muon Sites row.
NOT_STAGED_TEXT = "not staged"
#: A row the owner holds that has not been submitted.
STAGED_TEXT = "staged, not submitted"
#: The Band line's note when the hop's band ran with an earlier configuration of the hop.
EARLIER_CONFIGURATION_TEXT = "This band ran with an earlier configuration of the hop."
#: An endpoint line's short verdict for a minimum; its scope is in the status's tooltip.
ENDPOINT_MINIMUM_TEXT = "Minimum"
#: An endpoint line's short verdict for a result with unstable modes.
ENDPOINT_UNSTABLE_TEXT = "Unstable"
#: A Hessian job that completed without a result the card can read.
NO_READABLE_RESULT_TEXT = "completed, no readable result"
#: The Band line's note when the band shown is not from the job the status follows.
EARLIER_BAND_TEXT = "The band shown is from an earlier NEB job of this hop."
#: Leads the force a finished relaxation recorded while another job decides the line.
PREVIOUS_RELAXATION_TEXT = "Previous relaxation"
#: The caption of the one endpoint Hessian line of a hop between images of one site.
ENDPOINT_HESSIAN_CAPTION = "Endpoint Hessian"
#: An endpoint line's short verdict when the full cell cannot confirm the site is a minimum.
ENDPOINT_UNCONFIRMED_TEXT = f"Unconfirmed {WARNING_MARK}"
#: An endpoint line's short verdict when the full cell's host modes are unstable.
ENDPOINT_HOST_UNSTABLE_TEXT = f"Host unstable {WARNING_MARK}"
#: Why Open modes is unavailable for a Hessian result that names no mode file.
NO_MODE_FILE_TOOLTIP = "The mode file is not recorded for this Hessian result."

#: Why a transition state a running NEB job uses cannot be reclassified or removed.
HELD_BY_RUNNING_NEB_TOOLTIP = (
    "Wait for the NEB job to finish before reclassifying or removing its transition state."
)

_SCOPE_TEXT = {PHONON_SCOPE_MUON_ONLY: "muon only", PHONON_SCOPE_FULL_CELL: "full cell"}
#: Where a Hessian counts its unstable modes, by scope.
_SCOPE_WHERE = {
    PHONON_SCOPE_MUON_ONLY: "with the host fixed",
    PHONON_SCOPE_FULL_CELL: "in the full cell",
}


def farm_count_label(num_farms: int) -> str:
    """A hop's CASTEP task-farm count as the Hops table and the card show it: ``Off`` for one."""

    count = max(1, int(num_farms))
    return "Off" if count == 1 else str(count)


def relaxation_status_text(line: SiteRelaxationLine | None) -> str:
    """Word where ``Muon Sites > Relaxations`` stands on relaxing a transition state.

    ``not staged``, ``staged, not submitted``, the job's status, ``relaxed
    (2×2×2)`` with the cell it relaxed in, or why it cannot be staged.
    """

    if line is None or line.disposition is OwnerDisposition.MISSING:
        return NOT_STAGED_TEXT
    if line.disposition is OwnerDisposition.STAGED:
        return STAGED_TEXT
    if line.disposition is OwnerDisposition.USABLE:
        return f"relaxed ({line.supercell_label})" if line.supercell_label else "relaxed"
    if line.disposition is OwnerDisposition.INELIGIBLE:
        return line.reason
    if line.disposition is OwnerDisposition.STALE:
        return "earlier geometry"
    return line.status


def hop_card_model(
    projection: EnergyBarrierHopProjection,
    *,
    row_status: str,
    hessian_notes: tuple[str, ...] = (),
    band_notes: tuple[str, ...] = (),
    relaxation_differences: tuple[RelaxationSettingDifference, ...] = (),
    relaxation_defaults: StagedDefaults | None = None,
    hessian_scopes: Mapping[str, str] | None = None,
) -> HopCardModel:
    """Build the step card for ``projection``.

    ``row_status`` is the status the hop's row shows (``stale`` for a stale
    row), which the run, cancel and inspect buttons follow as the row menu does.
    ``hessian_notes`` are extra lines for the Saddle Hessian line (an
    imaginary mode's angle to the hop) and ``band_notes`` for the Band line.
    ``relaxation_differences`` are the settings the transition state's
    relaxation row was staged with that this hop's initial endpoint did not
    use (:func:`~mufinder.services.site_relaxations.relaxation_row_differences`),
    which the Relaxation line names. ``relaxation_defaults`` are the settings
    the staged row was left to the project's defaults for, which the line names
    too (:func:`staged_defaults_text`). ``hessian_scopes`` are the Modes
    Quantum Corrections gives the staged and running Hessian lines, by line id
    (``Muon only`` or ``Full cell``), which their statuses name.
    """

    p = projection
    frozen = p.is_stale or p.is_result_only
    lines: dict[str, HopCardLine] = {}
    actions: dict[str, HopCardAction] = {}

    # Each caveat shows once on the card, on the first line that has it.
    shown: set[str] = set()
    _direct_route(
        p,
        frozen,
        hessian_notes,
        (relaxation_differences, relaxation_defaults or StagedDefaults()),
        lines,
        actions,
        shown,
    )
    _name_hessian_scopes(p, lines, hessian_scopes or {})
    _neb_route(p, row_status, frozen, band_notes, lines, actions, shown)

    subheading_parts = []
    if p.length_ang is not None:
        subheading_parts.append(f"{p.length_ang:.4g} Å")
    if p.charge_state:
        subheading_parts.append(muon_charge_state_label(p.charge_state))
    subheading = "  ·  ".join(subheading_parts)
    if p.is_result_only:
        subheading += (
            "\nResult only: this band's hop is no longer generated, so only what is recorded shows."
        )
    elif p.is_stale and not p.invalid_reason:
        subheading += f"\nStale: {p.stale_reason}"
    return HopCardModel(
        key=p.key,
        heading=p.name or p.key,
        subheading=subheading.strip(),
        # Add hops found the hop is not a hop: said once, with a job or without.
        warning=p.invalid_reason,
        lines=lines,
        actions=actions,
    )


def _direct_route(
    p: EnergyBarrierHopProjection,
    frozen: bool,
    hessian_notes: tuple[str, ...],
    relaxation_comparison: tuple[tuple[RelaxationSettingDifference, ...], StagedDefaults],
    lines: dict[str, HopCardLine],
    actions: dict[str, HopCardAction],
    shown: set[str],
) -> None:
    link = p.link
    if p.is_result_only:
        # No hop is left to link a transition state to, and what the catalogue now
        # says of a saddle is not what the band recorded: the card shows no direct route.
        return
    if link.is_auto:
        lines["candidate"] = HopCardLine(status=AUTO_CANDIDATE_TEXT, tone="muted")
    elif link.stale_reason:
        lines["candidate"] = HopCardLine(
            status=f"{link.name or 'Linked transition state'} (stale)",
            details=(link.stale_reason,),
            tone="warning",
        )
    else:
        lines["candidate"] = HopCardLine(status=link.name)
    can_relink = p.row_state.can_change_saddle
    actions["choose_ts"] = HopCardAction(
        visible=not frozen,
        tooltip="Open the transition-state explorer for this hop to find, save or link a "
        "transition state.",
    )
    actions["unlink"] = HopCardAction(
        visible=not frozen and not link.is_auto,
        enabled=can_relink,
        tooltip=(
            "Remove the link, so the hop has no direct barrier and its NEB starts from Auto (IDPP)."
            if can_relink
            else "Wait for the NEB job to finish before changing its transition state."
        ),
    )

    readout = p.saddle
    saddle_actions = p.saddle_actions
    if readout is not None and saddle_actions is not None and not link.stale_reason:
        lines["relaxation"] = _relaxation_line(p, *relaxation_comparison)
        actions.update(relaxation_card_actions(p))
        lines["hessian"] = hessian_card_line(p.saddle_hessian, role="saddle", notes=hessian_notes)
        actions["open_modes"] = _open_modes_action(
            p.saddle_hessian,
            tooltip="Open the phonon mode analysis for this transition state.",
        )
        _endpoint_hessian_lines(p, lines, actions)
        actions.update(hessian_card_actions(p))
        lines["hessian_batch"] = HopCardLine(visible=actions["run_missing_hessians"].visible)
        actions["nudge"] = HopCardAction(
            visible=not frozen and saddle_actions.can_nudge,
            enabled=can_relink,
            tooltip=(
                "Save a new transition state displaced along a transverse imaginary mode, "
                "off the ridge, and link it to this hop in place of this one."
                if can_relink
                else "Wait for the NEB job to finish before changing its transition state."
            ),
        )
        actions["mark_stopping"] = HopCardAction(
            visible=not frozen and saddle_actions.can_mark,
            enabled=not saddle_actions.held_by_running_neb,
            tooltip=(
                HELD_BY_RUNNING_NEB_TOOLTIP
                if saddle_actions.held_by_running_neb
                else "Reclassify this relaxed transition state as a stopping site."
            ),
        )

    direct = p.direct
    if direct is not None and direct.comparable and direct.forward_eV is not None:
        status, details = _energy_lines(direct, shown)
        missing = _missing_zpe_text(p, direct)
        lines["result"] = HopCardLine(
            status=status,
            details=(*details, *((missing,) if missing else ()), DIRECT_RESULT_TEXT),
        )
    elif direct is not None and (direct.caveats or direct.notes):
        lines["result"] = HopCardLine(
            status="No comparable energy difference",
            details=_once((*direct.caveats, *direct.notes), shown),
            tone="warning",
        )
    elif not link.is_auto:
        lines["result"] = HopCardLine(status="No energy difference yet", tone="muted")


#: The Relaxation line's actions that act on the Muon Sites row the card shows.
RELAXATION_ROW_ACTIONS = (
    "configure_relaxation",
    "run_relaxation_local",
    "run_relaxation_cluster",
    "remove_relaxation",
    "cancel_relaxation",
    "inspect_relaxation",
)


def relaxation_card_actions(p: EnergyBarrierHopProjection) -> dict[str, HopCardAction]:
    """The Relaxation line's buttons, by where ``Muon Sites > Relaxations`` stands.

    ``Stage relaxation`` for a transition state the page has no row for;
    ``Configure…``, ``Run local``, ``Run on cluster`` and ``Remove row`` for a
    staged row; ``Cancel`` for a queued or running job; for a job that
    failed, stopped or was cancelled, ``Inspect failure`` where the row menu
    offers it and the staged row's actions where the page runs it again; and
    the ``Muon Sites →`` link for any row. A completed relaxation is not run again
    from here, as the page does not run a completed row again. A stale or
    result-only hop offers none. The Energy Barriers controller checks an
    action against these again when it is invoked.
    """

    frozen = p.is_stale or p.is_result_only
    line = p.saddle_relaxation
    actions: dict[str, HopCardAction] = {}
    if frozen or p.saddle is None or p.saddle_actions is None or p.link.stale_reason:
        return actions
    disposition = line.disposition if line is not None else OwnerDisposition.MISSING
    status = line.status.strip().lower() if line is not None else ""
    staged = disposition is OwnerDisposition.STAGED
    rerun = disposition is OwnerDisposition.ENDED and row_status_can_run(status)
    actions["stage_relaxation"] = HopCardAction(
        visible=disposition is OwnerDisposition.MISSING and p.saddle_actions.can_stage,
        tooltip="Stage this transition state in Muon Sites > Relaxations with the calculation "
        "settings of this hop's initial site, without leaving this page.",
    )
    actions["configure_relaxation"] = HopCardAction(
        visible=staged or rerun,
        tooltip="Set the relaxation's CASTEP parameters, as its row's Configure… in Muon Sites "
        "does.",
    )
    actions["run_relaxation_local"] = HopCardAction(
        visible=staged or rerun, tooltip="Run this transition state's relaxation on this computer."
    )
    actions["run_relaxation_cluster"] = HopCardAction(
        visible=staged or rerun, tooltip="Run this transition state's relaxation on a cluster."
    )
    actions["remove_relaxation"] = HopCardAction(
        visible=staged and line is not None and line.job_id is None,
        tooltip="Remove the relaxation's row from Muon Sites > Relaxations.",
    )
    actions["cancel_relaxation"] = HopCardAction(
        visible=disposition is OwnerDisposition.ACTIVE,
        tooltip="Cancel this transition state's relaxation job.",
    )
    actions["inspect_relaxation"] = HopCardAction(
        visible=disposition is OwnerDisposition.ENDED and row_status_can_inspect(status),
        tooltip="Show why this transition state's relaxation job did not finish.",
    )
    actions["show_relaxation"] = HopCardAction(
        visible=line is not None and bool(line.row_key),
        tooltip="Show the relaxation's row in Muon Sites > Relaxations.",
    )
    return actions


#: How the card writes the units a cut-off or a k-point spacing may be stored in.
_UNIT_TEXT = {"ev": "eV", "mev": "meV", "ha": "Ha", "hartree": "Ha", "ry": "Ry", "1/ang": "Å⁻¹"}


def _settings_text(setting: str, value: object) -> str:
    """One relaxation setting in words, for the Relaxation line's comparison."""

    if setting == "supercell":
        matrix = tuple(tuple(int(item) for item in line) for line in value)  # type: ignore[union-attr]
        diagonal = all(matrix[i][j] == 0 for i in range(3) for j in range(3) if i != j)
        if not diagonal:
            # Two other matrices of one volume read alike by volume: name the matrix.
            rows = "; ".join(" ".join(str(item) for item in line) for line in matrix)
            return f"the [{rows}] supercell"
        label = supercell_matrix_label(matrix)
        return "the unit cell" if label == "unit cell" else f"a {label} supercell"
    if setting in ("cut_off_energy", "kpoint_mp_spacing"):
        default = "ev" if setting == "cut_off_energy" else "1/ang"
        quantity = relaxation_quantity(value, default)
        text = (
            f"{quantity[0]:g} {_UNIT_TEXT.get(quantity[1], quantity[1])}"
            if quantity is not None
            else str(value)
        )
        return (
            f"a cut-off of {text}"
            if setting == "cut_off_energy"
            else f"a k-point spacing of {text}"
        )
    if setting == "basis_precision":
        return f"{str(value).upper()} basis precision"
    grid = value.split() if isinstance(value, str) else value
    return f"a {'×'.join(_whole(part) for part in grid)} k-point grid"  # type: ignore[union-attr]


def _whole(part: object) -> str:
    """A k-point grid's division as written: ``5``, not the ``5.0`` it may be stored as."""

    try:
        return f"{float(part):g}"  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(part)


#: How the comparison starts, by where the relaxation's row stands.
_DIFFERENCES_LEAD = {
    OwnerDisposition.STAGED: "Staged with",
    OwnerDisposition.ACTIVE: "Running with",
}
#: What the Relaxation line says of a row staged without the initial site's settings.
STAGED_ON_DEFAULTS_TEXT = (
    "Staged with the project's default settings: the initial site's input files were not found."
)
#: The settings a staged row may be left to the project's defaults for, in the
#: order the line names them: its words and the input file that gives it.
_DEFAULTED_SETTINGS = {
    "cut_off_energy": ("cut-off", "param"),
    "basis_precision": ("basis precision", "param"),
    "kpoints": ("k-points", "cell"),
}
_INPUT_FILE_WORDS = {"param": "parameter file", "cell": "cell file"}


@dataclass(frozen=True, slots=True)
class StagedDefaults:
    """What a staged relaxation row was left to the project's defaults for.

    ``settings`` are among ``cut_off_energy``, ``basis_precision`` and
    ``kpoints``: those the row holds no value of its own for because the initial
    site's input file that gives them was not found. ``missing_files`` are those
    files (``param``, ``cell``).
    """

    settings: tuple[str, ...] = ()
    missing_files: tuple[str, ...] = ()


def staged_defaults_text(defaults: StagedDefaults) -> str:
    """Say which settings a staged row took from the project's defaults, and why.

    ``Staged with the project's default cut-off and basis precision: the
    initial site's parameter file was not found.`` With every setting
    defaulted and neither file found, :data:`STAGED_ON_DEFAULTS_TEXT`.
    """

    settings = [name for name in _DEFAULTED_SETTINGS if name in defaults.settings]
    if not settings:
        return ""
    if len(settings) == len(_DEFAULTED_SETTINGS) and set(defaults.missing_files) >= {
        "param",
        "cell",
    }:
        return STAGED_ON_DEFAULTS_TEXT
    files = list(dict.fromkeys(_DEFAULTED_SETTINGS[name][1] for name in settings))
    reason = (
        f"{_INPUT_FILE_WORDS[files[0]]} was not found"
        if len(files) == 1
        else "input files were not found"
    )
    names = listed([_DEFAULTED_SETTINGS[name][0] for name in settings])
    return f"Staged with the project's default {names}: the initial site's {reason}."


def relaxation_differences_text(
    differences: tuple[RelaxationSettingDifference, ...], *, disposition: OwnerDisposition
) -> str:
    """Say which settings a shared transition state's relaxation row does not share with the hop.

    ``Staged with a 2×2×2 supercell; this hop's endpoints use the unit cell:
    energies will not be comparable.`` The lead follows ``disposition``, the
    row's: ``Staged with`` before it runs, ``Running with`` while its job is
    queued or running, and ``Ran with`` once the job has finished or ended.
    """

    if not differences:
        return ""
    row = listed([_settings_text(item.setting, item.row_value) for item in differences])
    reference = listed([_settings_text(item.setting, item.reference_value) for item in differences])
    lead = _DIFFERENCES_LEAD.get(disposition, "Ran with")
    return f"{lead} {row}; this hop's endpoints use {reference}: energies will not be comparable."


def _relaxation_line(
    p: EnergyBarrierHopProjection,
    differences: tuple[RelaxationSettingDifference, ...] = (),
    defaults: StagedDefaults | None = None,
) -> HopCardLine:
    readout = p.saddle
    assert readout is not None
    line = readout.relaxation
    disposition = line.disposition if line is not None else OwnerDisposition.MISSING
    if disposition is OwnerDisposition.USABLE:
        tone = ""
    elif disposition in (OwnerDisposition.ACTIVE, OwnerDisposition.ENDED) and line is not None:
        tone = f"job:{line.status}"
    elif disposition is OwnerDisposition.INELIGIBLE:
        tone = "warning"
    else:
        tone = "muted"
    details: list[str] = []
    # Only a force a relaxation of this record measured; a Hessian's force is in the |F_μ| column.
    force = readout.recorded_muon_force_eV_per_A
    tolerance = readout.force_tolerance_eV_per_A
    if force is not None:
        details.append(
            f"Pre-constraint muon force {force:.3f} eV/Å (tolerance {tolerance:.3f} eV/Å)"
        )
    elif readout.muon_force_constraint == "symmetry":
        details.append("Pre-constraint muon force unavailable: symmetry fixes the muon's position.")
    elif readout.muon_force_constraint == "fixed":
        details.append("Pre-constraint muon force unavailable: the muon was held fixed.")
    elif readout.is_relaxed:
        details.append("Pre-constraint muon force not recorded.")
    if details and readout.is_relaxed and disposition is not OwnerDisposition.USABLE:
        # Another job decides the status: the force is the finished relaxation's.
        details = [f"{PREVIOUS_RELAXATION_TEXT}: {details[0][0].lower()}{details[0][1:]}"]
    warnings: list[str] = []
    defaulted = staged_defaults_text(defaults) if defaults is not None else ""
    if defaulted and disposition is OwnerDisposition.STAGED:
        warnings.append(defaulted)
    conflict = relaxation_differences_text(differences, disposition=disposition)
    if conflict:
        warnings.append(conflict)
    return HopCardLine(
        status=relaxation_status_text(line),
        details=tuple(details),
        tone=tone,
        warnings=tuple(warnings),
        # Once staged, the link would sit beside the status in the slot that
        # ``Stage relaxation`` has just left, under the pointer; it goes below instead.
        link_under_status=disposition is OwnerDisposition.STAGED,
    )


def _name_hessian_scopes(
    p: EnergyBarrierHopProjection, lines: dict[str, HopCardLine], scopes: Mapping[str, str]
) -> None:
    """Name the Mode of each staged or running Hessian line: ``staged · muon only``."""

    for line_id, line in hessian_card_lines(p):
        scope = scopes.get(line_id, "")
        card_line = lines.get(line_id)
        if not scope or card_line is None:
            continue
        if line.disposition is OwnerDisposition.STAGED:
            status = f"staged · {scope.lower()}"
        elif line.disposition is OwnerDisposition.ACTIVE:
            status = f"{card_line.status} · {scope.lower()}"
        else:
            continue
        lines[line_id] = replace(card_line, status=status)


def _endpoint_hessian_lines(
    p: EnergyBarrierHopProjection,
    lines: dict[str, HopCardLine],
    actions: dict[str, HopCardAction],
) -> None:
    """The initial and final endpoints' Hessian lines, or one line for a same-site hop."""

    same_site = p.same_site_endpoints
    for line_id, action_id, hessian, which in (
        ("initial_hessian", "open_initial_modes", p.initial_hessian, "initial"),
        ("final_hessian", "open_final_modes", p.final_hessian, "final"),
    ):
        if hessian is None:
            continue
        line = hessian_card_line(hessian, role="endpoint")
        if same_site:
            which = "endpoint"
            line = replace(line, caption=ENDPOINT_HESSIAN_CAPTION)
        lines[line_id] = line
        actions[action_id] = _open_modes_action(
            hessian,
            tooltip=f"Open the phonon mode analysis for the {which} site.",
            accessible_name=f"Open {which} Hessian modes",
        )


def hessian_card_lines(p: EnergyBarrierHopProjection) -> tuple[tuple[str, MuonHessianLine], ...]:
    """The card's Hessian lines, by line id, as the card shows them: the saddle's, then the endpoints'.

    None for a hop with no linked saved transition state, a stale link or a
    band whose hop is gone, as the card then shows no Hessian line.
    """

    if p.is_result_only or p.saddle is None or p.saddle_actions is None or p.link.stale_reason:
        return ()
    found = (
        ("hessian", p.saddle_hessian),
        ("initial_hessian", p.initial_hessian),
        ("final_hessian", p.final_hessian),
    )
    return tuple((line_id, line) for line_id, line in found if line is not None)


def missing_hessian_lines(
    p: EnergyBarrierHopProjection,
) -> tuple[tuple[str, MuonHessianLine], ...]:
    """The Hessian lines Quantum Corrections has neither a row nor a job for, one per source."""

    if p.is_stale or p.is_result_only:
        return ()
    seen: set[str] = set()
    missing: list[tuple[str, MuonHessianLine]] = []
    for line_id, line in hessian_card_lines(p):
        if line.disposition is not OwnerDisposition.MISSING or not line.source_key:
            continue
        if line.source_key in seen:
            continue
        seen.add(line.source_key)
        missing.append((line_id, line))
    return tuple(missing)


def hessian_role_word(p: EnergyBarrierHopProjection, line_id: str) -> str:
    """What a Hessian line's site is to the hop: ``saddle``, ``initial site``, ``final site``,
    or ``endpoint`` for the one line of a hop between images of one site."""

    if line_id == "hessian":
        return "saddle"
    if p.same_site_endpoints:
        return "endpoint"
    return "initial site" if line_id == "initial_hessian" else "final site"


#: Each Hessian line's actions on its Quantum Corrections row: action id → (line id, verb).
HESSIAN_ROW_ACTIONS: dict[str, tuple[str, str]] = {
    hessian_action_id(verb, role): (line_id, verb)
    for line_id, role in HESSIAN_LINE_ROLES.items()
    for verb in ("configure", "run_local", "run_cluster", "cancel", "inspect", "show")
}

_HESSIAN_TOOLTIPS = {
    "configure": "Set this Hessian's CASTEP parameters, as its row's Configure… in Quantum "
    "Corrections does.",
    "run_local": "Run this Hessian's Quantum Corrections row on this computer.",
    "run_cluster": "Run this Hessian's Quantum Corrections row on a cluster.",
    "cancel": "Cancel this Hessian's job.",
    "inspect": "Show why this Hessian's job did not finish.",
    "show": "Show this Hessian's row in Quantum Corrections, where it is run again.",
}


def hessian_card_actions(p: EnergyBarrierHopProjection) -> dict[str, HopCardAction]:
    """The Hessian lines' buttons, by where Quantum Corrections stands on each.

    ``Run missing Hessians…`` submits a muon-only Hessian for every line
    Quantum Corrections has neither a row nor a job for, with their count;
    it shows only while there is one and the hop is neither stale nor
    result-only. Each line then offers, through its Quantum Corrections row:
    ``Configure…``, ``Run local`` and ``Run on cluster`` for a staged row;
    ``Cancel`` for a queued or running job; ``Inspect failure`` for a job
    that ended without a result; and the ``Quantum Corrections →`` link for
    a row or a job that is not running and has no usable result (a running
    job is in the Job Dashboard, a usable result offers ``Open modes``). A result is never run
    again from here, except the saddle's own ``Run muon Hessian…`` for a
    result from an earlier geometry or in another scope, or a job that
    ended, which goes through Quantum Corrections' own questions before it
    replaces anything. The Energy Barriers controller checks an action
    against these again when it is invoked.
    """

    actions: dict[str, HopCardAction] = {}
    lines = hessian_card_lines(p)
    if not lines:
        return actions
    frozen = p.is_stale or p.is_result_only
    missing = missing_hessian_lines(p)
    roles = [hessian_role_word(p, line_id) for line_id, _line in missing]
    actions["run_missing_hessians"] = HopCardAction(
        visible=bool(missing) and not frozen,
        text=f"Run {plural(len(missing), 'missing Hessian')}…" if missing else "",
        tooltip=(
            f"Run a muon-only Hessian in Quantum Corrections for the "
            f"{listed(roles)}, which {'has' if len(roles) == 1 else 'have'} none yet. "
            "Nothing that has a result or a job is run again."
        )
        if missing
        else "",
    )
    if frozen:
        return actions
    for line_id, line in lines:
        role = HESSIAN_LINE_ROLES[line_id]
        word = "endpoint" if p.same_site_endpoints and line_id == "initial_hessian" else role
        disposition = line.disposition
        shown = {
            "configure": disposition is OwnerDisposition.STAGED,
            "run_local": disposition is OwnerDisposition.STAGED,
            "run_cluster": disposition is OwnerDisposition.STAGED,
            "cancel": disposition is OwnerDisposition.ACTIVE,
            # As the row menu's: a failed or stopped job, not a cancelled one.
            "inspect": disposition is OwnerDisposition.ENDED
            and row_status_can_inspect(line.status),
            # A usable result's line offers Open modes instead, and a running job is in
            # the Job Dashboard, which keeps the card short.
            "show": disposition not in (OwnerDisposition.USABLE, OwnerDisposition.ACTIVE)
            and (line.job_id is not None or disposition is OwnerDisposition.STAGED),
        }
        for verb, visible in shown.items():
            actions[hessian_action_id(verb, role)] = HopCardAction(
                visible=visible,
                tooltip=_HESSIAN_TOOLTIPS[verb],
                accessible_name=hessian_action_name(verb, word) if word != role else "",
            )
    saddle = p.saddle_hessian
    rerun = saddle is not None and saddle.disposition in (
        OwnerDisposition.STALE,
        OwnerDisposition.DIFFERENT_SCOPE,
        OwnerDisposition.ENDED,
    )
    actions["run_hessian"] = HopCardAction(
        visible=rerun,
        tooltip="Run this transition state's muon-only Hessian again through Quantum "
        "Corrections, which asks before it replaces a result.",
    )
    return actions


def hessian_batch_status(
    outcomes: tuple[MuonHessianSubmission, ...],
    roles: Mapping[str, str],
) -> str:
    """The status bar's one sentence on a batch of missing Hessians, by role.

    ``Submitted 2 muon Hessians; skipped the saddle: not relaxed``. ``roles``
    names each source key's role (:func:`hessian_role_word`).
    """

    submitted = [item for item in outcomes if item.outcome == "submitted"]
    parts = [
        f"Submitted {plural(len(submitted), 'muon Hessian')}"
        if submitted
        else "No muon Hessians submitted"
    ]
    skipped = [item for item in outcomes if item.outcome == "skipped"]
    refused = [item for item in outcomes if item.outcome == "refused"]
    parts.extend(
        f"skipped the {roles.get(item.source_key, 'site')}: {item.reason}" for item in skipped
    )
    if refused and (submitted or skipped):
        names = listed([f"the {roles.get(item.source_key, 'site')}" for item in refused])
        parts.append(f"{names} {'was' if len(refused) == 1 else 'were'} not submitted")
    return "; ".join(parts)


def _open_modes_action(
    line: MuonHessianLine | None, *, tooltip: str, accessible_name: str = ""
) -> HopCardAction:
    """Open modes for a Hessian result: shown for any result, enabled once it names its mode file."""

    has_result = line is not None and line.result_id is not None
    recorded = has_result and line is not None and line.phonon_file_recorded
    return HopCardAction(
        visible=has_result,
        enabled=recorded,
        tooltip=tooltip if recorded or not has_result else NO_MODE_FILE_TOOLTIP,
        accessible_name=accessible_name,
    )


#: The verdicts that read a relaxed geometry's curvature, which holds only once the force
#: check has passed.
_COUNTED_VERDICTS = frozenset(
    {
        HessianVerdictKind.FIRST_ORDER_SADDLE,
        HessianVerdictKind.LOCAL_MINIMUM,
        HessianVerdictKind.HIGHER_ORDER_SADDLE,
        HessianVerdictKind.NEAR_ZERO_MODE,
        HessianVerdictKind.HOST_INSTABILITY,
    }
)


def hessian_is_pre_screen(verdict: HessianSaddleVerdict, *, held_by_symmetry: bool = False) -> bool:
    """Whether a Hessian verdict counts modes at a geometry not shown to be stationary.

    So it is when the geometry is not a relaxation result, when the relaxation's
    unconstrained muon force exceeds its tolerance, or when no such force is
    recorded. ``held_by_symmetry`` (the finished relaxation the Hessian read held
    the muon on a symmetry element,
    :func:`~mufinder.services.muon_hessians.relaxation_held_muon_by_symmetry`)
    stands in for a missing force: across the element the force is zero by
    symmetry if the host kept that symmetry (an assumption, not checked) and
    the relaxation converged the rest. A recorded force over
    tolerance stays a pre-screen whatever the constraint.
    """

    if verdict.kind in (
        HessianVerdictKind.UNRELAXED_ESTIMATE,
        HessianVerdictKind.NON_STATIONARY_FORCE,
    ):
        return True
    return (
        verdict.kind in _COUNTED_VERDICTS
        and verdict.unconstrained_muon_force_eV_per_A is None
        and not held_by_symmetry
    )


#: Why a symmetry-held relaxation counts as force-checked without a recorded force.
HELD_BY_SYMMETRY_TEXT = (
    "The muon is held on a symmetry element: the force across it is zero by symmetry if "
    "the host kept that symmetry, which is not checked, and the relaxation converged the rest."
)


def unstable_modes_text(count: int, scope: str | None) -> str:
    """A count of unstable modes in the Hessian's scope: ``One unstable mode with the host fixed``.

    Only a Hessian result at a geometry whose force check passed is worded so;
    a pre-screen counts in digits (:func:`hessian_verdict_wording`).
    """

    where = _SCOPE_WHERE.get(scope or "", _SCOPE_WHERE[PHONON_SCOPE_FULL_CELL])
    if count == 0:
        return f"No unstable mode {where}"
    if count == 1:
        return f"One unstable mode {where}"
    return f"{count} unstable modes {where}"


def hessian_verdict_wording(
    verdict: HessianSaddleVerdict, *, held_by_symmetry: bool = False
) -> tuple[str, str]:
    """The Energy Barriers page's words for a Hessian verdict: ``(status, detail)``.

    The words claim no more than the Hessian shows. A count of unstable modes
    is a curvature count in the Hessian's scope (the muon's three coordinates
    with the host fixed, or the chosen cell); it does not say which sites the
    geometry joins. A Hessian at a geometry that is not a relaxation result, or
    whose force check failed or could not be made, is a ``Pre-screen`` with its
    count in digits; ``held_by_symmetry`` is :func:`hessian_is_pre_screen`'s, and
    when it stands in for a missing force the detail says why. The checks behind each verdict are
    :func:`~mufinder.services.quantum_results.evaluate_hessian_saddle_verdict`'s.
    """

    status, detail = _verdict_wording(verdict, held_by_symmetry=held_by_symmetry)
    if (
        held_by_symmetry
        and verdict.unconstrained_muon_force_eV_per_A is None
        and verdict.kind in _COUNTED_VERDICTS
    ):
        detail = f"{detail} {HELD_BY_SYMMETRY_TEXT}" if detail else HELD_BY_SYMMETRY_TEXT
    return status, detail


def _verdict_wording(verdict: HessianSaddleVerdict, *, held_by_symmetry: bool) -> tuple[str, str]:
    scope = verdict.phonon_scope
    where = _SCOPE_WHERE.get(scope, _SCOPE_WHERE[PHONON_SCOPE_FULL_CELL])
    count = verdict.total_morse_index
    kind = verdict.kind
    flags = verdict.flags
    near_zero = verdict.muon_near_zero_count > 0 or verdict.host_near_zero_count > 0
    if kind is HessianVerdictKind.INCOMPLETE and "incomplete_muon_modes" in flags:
        return _sentence_case(verdict.label), verdict.detail
    if hessian_is_pre_screen(verdict, held_by_symmetry=held_by_symmetry):
        # Without the full-cell spectrum only the muon modes were counted.
        spectrum_missing = "incomplete_full_spectrum" in flags
        if spectrum_missing:
            count, counted_where = verdict.muon_morse_index, ""
            noun = "unstable muon mode"
        else:
            counted_where, noun = f" {where}", "unstable mode"
        host_unchecked = spectrum_missing or "acoustic_modes_unverified" in flags
        if near_zero:
            status = f"{PRE_SCREEN_TEXT}: near-zero mode {WARNING_MARK}"
        else:
            host = 0 if spectrum_missing else verdict.host_imaginary_count
            # One unstable muon mode is what a saddle's pre-screen looks for; anything else warns.
            quiet = (
                count == 1
                and host == 0
                and kind is not HessianVerdictKind.NON_STATIONARY_FORCE
                and not host_unchecked
            )
            mark = "" if quiet else f" {WARNING_MARK}"
            of_host = f", {host} of the host" if host else ""
            status = f"{PRE_SCREEN_TEXT}: {plural(count, noun)}{counted_where}{of_host}{mark}"
        if kind is HessianVerdictKind.UNRELAXED_ESTIMATE:
            detail = (
                "The Hessian was computed on a geometry that is not a relaxation result, so "
                "its modes are a pre-screen."
            )
        elif kind is HessianVerdictKind.NON_STATIONARY_FORCE:
            force = verdict.unconstrained_muon_force_eV_per_A or 0.0
            detail = (
                f"The unconstrained muon force |F_μ| = {force:.4f} eV/Å exceeds the force "
                f"tolerance {verdict.force_tolerance_eV_per_A:g} eV/Å, so the modes are a "
                "pre-screen."
            )
        else:
            detail = (
                "No unconstrained muon force is recorded for this geometry, so it is not "
                "checked against the force tolerance and its modes are a pre-screen."
            )
        if near_zero:
            detail += " At least one mode is near zero, so its curvature sign is uncertain."
        if spectrum_missing:
            detail += (
                " The full-cell spectrum is missing or unreadable, so only the muon modes "
                "are counted."
            )
        elif host_unchecked:
            detail += (
                " The full-cell spectrum lacks three near-zero acoustic modes, so the host's "
                "own modes cannot be checked."
            )
        return status, detail
    if kind is HessianVerdictKind.INCOMPLETE and "incomplete_full_spectrum" in flags:
        return (
            f"Incomplete full-cell spectrum {WARNING_MARK}",
            "The full-cell spectrum is missing or unreadable, so the host's own modes "
            "cannot be checked.",
        )
    if kind is HessianVerdictKind.INCOMPLETE:
        return (
            f"Unverified acoustic modes {WARNING_MARK}",
            "The full-cell spectrum lacks three near-zero acoustic modes, so the host's own "
            "modes cannot be checked.",
        )
    if kind is HessianVerdictKind.NEAR_ZERO_MODE:
        return f"Near-zero mode {WARNING_MARK}", verdict.detail
    if kind is HessianVerdictKind.HOST_INSTABILITY:
        host = verdict.host_imaginary_count
        frequencies = ", ".join(f"{freq:.1f}" for freq in verdict.host_imaginary_frequencies_cm)
        listed_host = f" ({frequencies} cm⁻¹)" if frequencies else ""
        detail = (
            f"The host has {plural(host, 'imaginary mode')}{listed_host} beyond the three "
            "acoustic modes: the host lattice is unstable in this cell."
            if "acoustic_modes_unverified" not in flags
            else f"The host has {plural(host, 'imaginary mode')}{listed_host}, and the spectrum "
            "lacks three near-zero acoustic modes, so the host's own modes cannot be checked."
        )
        return (
            f"{plural(count, 'unstable mode')} {where}, {host} of the host {WARNING_MARK}",
            detail,
        )
    if kind is HessianVerdictKind.FIRST_ORDER_SADDLE:
        detail = (
            "A curvature count in the muon's three coordinates with the host held fixed; it "
            "does not show which sites this geometry joins."
            if scope == PHONON_SCOPE_MUON_ONLY
            else "Every host mode beyond the three acoustic modes is real in this cell; the count "
            "does not show which sites this geometry joins."
        )
        return unstable_modes_text(1, scope), detail
    if kind is HessianVerdictKind.LOCAL_MINIMUM:
        return f"{unstable_modes_text(0, scope)} {WARNING_MARK}", verdict.detail
    if kind is HessianVerdictKind.HIGHER_ORDER_SADDLE:
        return (
            f"{unstable_modes_text(count, scope)} {WARNING_MARK}",
            "Nudge off the ridge along a transverse imaginary mode and relax again.",
        )
    return _sentence_case(verdict.label), verdict.detail


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]


def hessian_card_line(
    line: MuonHessianLine | None, *, role: HessianRole, notes: tuple[str, ...] = ()
) -> HopCardLine:
    """Word where one muon Hessian stands with Quantum Corrections, for a card line.

    ``role`` is what the site is to the hop: its ``saddle``, or an ``endpoint``.
    A result is worded by :func:`hessian_verdict_wording`, as far as its scope
    and its checks allow; one on an earlier geometry says so; a saddle result in
    another scope than the muon-only one asked for names its scope. An
    endpoint's result keeps to one row, its short verdict and its ZPE
    (``Minimum · ZPE 600 meV``), with the full wording, its scope and its detail
    in the status's tooltip; it speaks of the endpoint's local stability only.
    """

    if line is None or line.disposition is OwnerDisposition.MISSING:
        return HopCardLine(status=NOT_RUN_TEXT, details=notes, tone="muted")
    if line.disposition is OwnerDisposition.STAGED:
        return HopCardLine(status=STAGED_TEXT, details=notes, tone="muted")
    if line.disposition is OwnerDisposition.ENDED and line.job_state is JobStatus.COMPLETED:
        return HopCardLine(status=NO_READABLE_RESULT_TEXT, details=notes, tone="warning")
    if line.disposition in (OwnerDisposition.ACTIVE, OwnerDisposition.ENDED):
        return HopCardLine(status=line.status, details=notes, tone=f"job:{line.status}")
    if line.disposition is OwnerDisposition.INELIGIBLE:
        return HopCardLine(status=line.reason, details=notes, tone="warning")

    verdict = line.verdict
    held = line.muon_held_by_symmetry
    pre_screen = verdict is not None and hessian_is_pre_screen(verdict, held_by_symmetry=held)
    status, verdict_detail = (
        hessian_verdict_wording(verdict, held_by_symmetry=held) if verdict else ("completed", "")
    )
    # Where the verdict's words are for a transition state, an endpoint gets its own.
    endpoint_detail = _endpoint_detail(line) if role == "endpoint" else None
    if endpoint_detail is not None:
        held_clause = HELD_BY_SYMMETRY_TEXT if HELD_BY_SYMMETRY_TEXT in verdict_detail else ""
        status = endpoint_detail[0]
        verdict_detail = " ".join(text for text in (endpoint_detail[1], held_clause) if text)
    mark = ""
    if line.disposition is OwnerDisposition.STALE:
        mark = "unconfirmed" if line.source_state is PhononZpeSource.UNCONFIRMED else "earlier"
        status = f"{status} ({mark} geometry)"
    # A minimum is what an endpoint should be.
    endpoint_minimum = (
        role == "endpoint"
        and not pre_screen
        and verdict is not None
        and verdict.kind is HessianVerdictKind.LOCAL_MINIMUM
    )
    details: list[str] = []
    if verdict_detail:
        details.append(verdict_detail)
    # The saddle's Hessian is asked for with the host fixed; whatever else is
    # wrong with a result, one in another scope says so.
    if role == "saddle" and line.scope is not None and line.scope != PHONON_SCOPE_MUON_ONLY:
        details.append(
            f"Computed for the {_SCOPE_TEXT.get(line.scope, line.scope)}, not a muon-only Hessian."
        )
    zpe = f"ZPE {round(line.zpe_eV * MEV_PER_EV):d} meV" if line.zpe_eV is not None else ""
    if zpe:
        details.append(f"{zpe} ({mark} geometry)" if mark else zpe)
    details.extend(notes)
    endpoint_unstable = (
        role == "endpoint"
        and verdict is not None
        and verdict.kind
        in (HessianVerdictKind.FIRST_ORDER_SADDLE, HessianVerdictKind.HIGHER_ORDER_SADDLE)
    )
    warning = (
        bool(mark)
        or pre_screen
        or endpoint_unstable
        or (
            not endpoint_minimum
            and ((verdict is not None and verdict.is_warning) or WARNING_MARK in status)
        )
    )
    tone = "warning" if warning else ""
    if role == "saddle":
        return HopCardLine(status=status, details=tuple(details), tone=tone)
    short = _endpoint_short_text(line)
    if mark:
        short = f"{short} ({mark})"
    return HopCardLine(
        status=" · ".join(text for text in (short, zpe) if text),
        tone=tone,
        tooltip="\n".join((status, *details)),
    )


def _endpoint_short_text(line: MuonHessianLine) -> str:
    """An endpoint verdict in a word or two, so the line keeps to one row."""

    verdict = line.verdict
    if verdict is None:
        return "completed"
    if hessian_is_pre_screen(verdict, held_by_symmetry=line.muon_held_by_symmetry):
        return PRE_SCREEN_TEXT
    if verdict.kind is HessianVerdictKind.LOCAL_MINIMUM:
        return ENDPOINT_MINIMUM_TEXT
    if verdict.kind in (
        HessianVerdictKind.FIRST_ORDER_SADDLE,
        HessianVerdictKind.HIGHER_ORDER_SADDLE,
    ):
        return ENDPOINT_UNSTABLE_TEXT
    if verdict.kind is HessianVerdictKind.HOST_INSTABILITY:
        return ENDPOINT_HOST_UNSTABLE_TEXT
    if _full_cell_unverified(line):
        return ENDPOINT_UNCONFIRMED_TEXT
    return hessian_verdict_wording(verdict, held_by_symmetry=line.muon_held_by_symmetry)[0]


def _full_cell_unverified(line: MuonHessianLine) -> bool:
    """Whether a full-cell result could not check the host's own modes."""

    verdict = line.verdict
    return (
        verdict is not None
        and verdict.kind is HessianVerdictKind.INCOMPLETE
        and bool({"incomplete_full_spectrum", "acoustic_modes_unverified"} & verdict.flags)
    )


def _endpoint_detail(line: MuonHessianLine) -> tuple[str, str] | None:
    """An endpoint's verdict and its detail where the page's saddle words do not fit it.

    ``None`` where they do: a pre-screen, a near-zero mode or an incomplete set
    of muon modes reads the same for any site.
    """

    verdict = line.verdict
    if verdict is None or hessian_is_pre_screen(
        verdict, held_by_symmetry=line.muon_held_by_symmetry
    ):
        return None
    if verdict.kind is HessianVerdictKind.LOCAL_MINIMUM:
        minimum = (
            MUON_ONLY_MINIMUM_TEXT
            if line.scope == PHONON_SCOPE_MUON_ONLY
            else FULL_CELL_MINIMUM_TEXT
        )
        return minimum, ""
    if verdict.kind in (
        HessianVerdictKind.FIRST_ORDER_SADDLE,
        HessianVerdictKind.HIGHER_ORDER_SADDLE,
    ):
        return unstable_modes_text(
            verdict.muon_morse_index, line.scope
        ), "The site is not a minimum."
    if verdict.kind is HessianVerdictKind.HOST_INSTABILITY:
        return (
            f"Unstable host modes in the full cell {WARNING_MARK}",
            "The full cell has imaginary host modes, so the site is not confirmed as a minimum.",
        )
    if _full_cell_unverified(line):
        why = (
            "is missing or unreadable"
            if "incomplete_full_spectrum" in verdict.flags
            else "lacks its three near-zero acoustic modes"
        )
        return (
            f"Minimum unconfirmed in the full cell {WARNING_MARK}",
            f"The full-cell spectrum {why}, so the host's modes cannot be checked "
            "to confirm the site is a minimum in the full cell.",
        )
    return None


#: How the barrier evaluator's notes start when they say why a role's ZPE was left out.
_EXCLUDED_ZPE_PREFIXES = {
    "saddle": ("Transition-state ZPE was excluded", "Unrelaxed transition-state ZPE was excluded"),
    "initial": ("Initial-site ZPE was excluded",),
    "final": ("Final-site ZPE was excluded",),
}


def _missing_zpe_text(p: EnergyBarrierHopProjection, direct: HopBarrierEnergies) -> str:
    """Which Hessians the direct ΔZPE lacks, as the barrier evaluator decided, else ``""``.

    A Hessian the evaluator's own notes already say was excluded, and why, is not named again.
    """

    evaluation = direct.evaluation
    if evaluation is None:
        return ""
    forward_missing = evaluation.quantum_forward_eV is None
    reverse_missing = evaluation.quantum_reverse_eV is None
    if not (forward_missing or reverse_missing):
        return ""
    explained = {
        role
        for role, prefixes in _EXCLUDED_ZPE_PREFIXES.items()
        if any(text.startswith(prefixes) for text in (*direct.caveats, *direct.notes))
    }
    names: list[str] = []
    if evaluation.saddle_zpe_eV is None and "saddle" not in explained:
        names.append("saddle")
    endpoint = "endpoint" if p.same_site_endpoints else ""
    if forward_missing and evaluation.reactant_zpe_eV is None and "initial" not in explained:
        names.append(endpoint or "initial")
    if reverse_missing and evaluation.product_zpe_eV is None and "final" not in explained:
        names.append(endpoint or "final")
    names = list(dict.fromkeys(names))
    if not names:
        return ""
    if len(names) == 1:
        return f"ΔZPE needs a usable {names[0]} Hessian."
    joined = ", ".join(names[:-1]) + f" and {names[-1]}"
    return f"ΔZPE needs usable {joined} Hessians."


def _once(texts: tuple[str, ...] | list[str], shown: set[str]) -> tuple[str, ...]:
    """``texts`` without those the card already shows, which it then counts as shown."""

    kept: list[str] = []
    for text in texts:
        if text and text not in shown:
            shown.add(text)
            kept.append(text)
    return tuple(kept)


def _energy_lines(energies: HopBarrierEnergies, shown: set[str]) -> tuple[str, tuple[str, ...]]:
    """The forward and reverse barriers, then the rest of ``energies``' lines."""

    barriers = (
        f"Forward {format_energy_mev(energies.forward_eV, signed=True)}  ·  "
        f"Reverse {format_energy_mev(energies.reverse_eV, signed=True)}"
    )
    details: list[str] = []
    if energies.forward_with_zpe_eV is not None or energies.reverse_with_zpe_eV is not None:
        details.append(
            f"Fwd + ΔZPE {format_energy_mev(energies.forward_with_zpe_eV, signed=True)}  ·  "
            f"Reverse + ΔZPE {format_energy_mev(energies.reverse_with_zpe_eV, signed=True)}"
        )
    if energies.endpoint_delta_eV is not None:
        details.append(f"Endpoint ΔE {format_energy_mev(energies.endpoint_delta_eV, signed=True)}")
    details.extend(_once((*energies.caveats, *energies.notes), shown))
    return barriers, tuple(details)


def _seed_text(p: EnergyBarrierHopProjection) -> str:
    seed = p.submitted_seed
    if seed is None or not seed.seeding_mode:
        return ""
    if seed.seeding_mode == "auto_idpp":
        return AUTO_SEED_TEXT
    name = seed.saddle_site_name or "a transition state"
    return f"{name} ({'unrelaxed' if seed.seeding_mode == 'unrelaxed_ts' else 'relaxed'})"


def _live_seed_text(p: EnergyBarrierHopProjection) -> str:
    """What a band submitted now would record as its seed, in :func:`_seed_text`'s words."""

    link = p.link
    if link.is_auto:
        return AUTO_SEED_TEXT
    relaxed = p.saddle is not None and p.saddle.is_relaxed
    return f"{link.name or 'a transition state'} ({'relaxed' if relaxed else 'unrelaxed'})"


def _neb_route(
    p: EnergyBarrierHopProjection,
    row_status: str,
    frozen: bool,
    band_notes: tuple[str, ...],
    lines: dict[str, HopCardLine],
    actions: dict[str, HopCardAction],
    shown: set[str],
) -> None:
    link = p.link
    # The Candidate line names the linked transition state; the seed only refers to it.
    if link.is_auto:
        seed_status, seed_tone = AUTO_SEED_TEXT, "muted"
    elif link.stale_reason:
        seed_status, seed_tone = f"{LINKED_SEED_TEXT} (stale)", "warning"
    else:
        relaxed = p.saddle is not None and p.saddle.is_relaxed
        seed_status, seed_tone = f"{LINKED_SEED_TEXT} ({'relaxed' if relaxed else 'unrelaxed'})", ""
    seed_details: list[str] = []
    if link.stale_reason and "candidate" not in lines:
        seed_details.extend(_once((link.stale_reason,), shown))
    elif link.stale_reason:
        shown.add(link.stale_reason)
    submitted = _seed_text(p) if p.neb_job_id is not None else ""
    if p.is_result_only:
        # No hop is left to link: the seed is what the band recorded, if it did.
        seed_status, seed_tone = (submitted, "") if submitted else (SEED_NOT_RECORDED_TEXT, "muted")
        seed_details = []
    # A band keeps what it was submitted with: say so whenever that reads differently
    # from the live link (another site, a renamed one, or one relaxed since or no longer).
    elif submitted and (p.seed_differs_from_link or submitted != _live_seed_text(p)):
        seed_details.append(f"Submitted with: {submitted}")
    lines["seed"] = HopCardLine(status=seed_status, details=tuple(seed_details), tone=seed_tone)
    state = p.row_state
    status_word = state.status.strip()
    can_choose = state.can_change_saddle
    actions["choose_seed"] = HopCardAction(
        visible=not frozen,
        enabled=can_choose,
        tooltip=(
            "Link a transition state for direct barriers and NEB seeding, or reset to Auto (IDPP)."
            if can_choose
            else "Wait for the NEB job to finish before changing its seed."
        ),
    )
    actions["reset_auto"] = HopCardAction(
        visible=not frozen and not link.is_auto,
        enabled=can_choose,
        tooltip=(
            "Remove the link, so the NEB starts from Auto (IDPP) and the hop has no direct barrier."
            if can_choose
            else "Wait for the NEB job to finish before changing its seed."
        ),
    )

    stale = state.stale or state.saddle_stale
    band_details: list[str] = []
    neb_line = p.neb_line
    # The status follows the active configuration's job, or else the hop's band;
    # what the band shows, or another configuration's job, says whose it is.
    if p.band_job_id is not None and p.band_job_id != p.neb_job_id:
        band_details.append(EARLIER_BAND_TEXT)
    elif (
        neb_line is not None
        and neb_line.job_id is not None
        and neb_line.job_id == p.neb_job_id
        and neb_line.definition_id is not None
        and not neb_line.in_active_definition
    ):
        band_details.append(EARLIER_CONFIGURATION_TEXT)
    if neb_line is not None and neb_line.job_id not in (None, p.neb_job_id, p.band_job_id):
        band_details.append(
            f"An earlier configuration of the hop has a NEB job: {neb_line.status}."
        )
    # A band whose hop is gone shows its farms only when its settings were kept.
    farms = f"Farms: {farm_count_label(p.farms)}" if not p.is_result_only or p.configured else ""
    neb = p.neb
    if neb is not None and neb.forward_eV is not None:
        barriers, details = _energy_lines(neb, shown)
        # The barriers show once, here; the profile below plots them.
        band_details.append(f"{HIGHEST_IMAGE_TEXT}: {barriers}")
        # Short facts share a line: the farms with the endpoint energy difference.
        endpoint = next((text for text in details if text.startswith("Endpoint ΔE")), "")
        rest = [text for text in details if text != endpoint]
        if farms or endpoint:
            band_details.append("  ·  ".join(text for text in (farms, endpoint) if text))
        band_details.extend(rest)
        farms = ""
        if p.neb_geometries_differ:
            band_details.append(
                "The band's highest image is not at the linked transition state's geometry."
            )
    elif neb is not None:
        band_details.extend(_once((*neb.caveats, *neb.notes), shown))
    if farms:
        band_details.insert(0, farms)
    band_details.extend(_once(band_notes, shown))
    tone = "warning" if stale else f"job:{status_word}"
    lines["band"] = HopCardLine(
        status=status_word or NOT_RUN_TEXT, details=tuple(band_details), tone=tone
    )

    lowered = row_status.strip().lower()
    can_run = not frozen and row_status_can_run(lowered)
    # Configure opens the hop's row as the row menu does, whatever band shows above.
    locked = not stale and workflow_row_is_locked(lowered)
    actions["configure"] = HopCardAction(
        visible=not frozen,
        text="Configured…" if p.configured or locked else "Configure…",
        tooltip=(
            "Inspect the NEB parameters for this hop."
            if locked
            else "Configure NEB parameters for this hop."
        ),
    )
    actions["run_local"] = HopCardAction(
        visible=can_run, tooltip="Run this hop's NEB on this computer."
    )
    actions["run_cluster"] = HopCardAction(
        visible=can_run, tooltip="Run this hop's NEB on a cluster."
    )
    actions["cancel"] = HopCardAction(
        visible=row_status_can_cancel(lowered), tooltip="Cancel this hop's NEB job."
    )
    actions["inspect"] = HopCardAction(
        visible=row_status_can_inspect(lowered),
        tooltip="Show why this hop's NEB job did not finish.",
    )
    actions["save_peak"] = HopCardAction(
        visible=p.can_promote_peak,
        tooltip="Save this completed NEB band's interior peak image as a transition state in "
        "the Site catalogue.",
    )


#: How a relaxation held the muon, for a catalogued site's note.
_MUON_CONSTRAINT_WORDS = {"symmetry": "muon held by symmetry", "fixed": "muon fixed"}


def catalogue_site_note(readout: CatalogueSiteReadout) -> CatalogueSiteNote:
    """Word what the records say of a catalogued site a transition-state candidate matches.

    The note's ``detail`` names the kind of site, its charge state, the relaxation
    and how it held the muon, where Quantum Corrections stands on its muon Hessian
    (as the card's Hessian lines word it) and, when the two relaxations are
    comparable, its energy against the hop's initial site.
    """

    role: HessianRole = "saddle" if readout.is_transition_state else "endpoint"
    hessian = hessian_card_line(readout.hessian, role=role)
    hessian_text = hessian.tooltip.split("\n")[0] if hessian.tooltip else hessian.status
    kind = "transition state" if readout.is_transition_state else "stopping site"
    facts = [f"catalogued {kind}"]
    if readout.charge_state:
        facts.append(muon_charge_state_label(readout.charge_state))
    relaxation = f"relaxation '{readout.run_label}'" if readout.run_label else "relaxed"
    constraint = _MUON_CONSTRAINT_WORDS.get(readout.muon_constraint, "")
    parts = [", ".join(facts), f"{relaxation}, {constraint}" if constraint else relaxation]
    hessian_text = hessian_text or NOT_RUN_TEXT
    parts.append(f"muon Hessian: {hessian_text[:1].lower()}{hessian_text[1:]}")
    if readout.relative_energy_eV is not None:
        parts.append(
            f"ΔE {format_whole_mev(readout.relative_energy_eV, signed=True)} from the initial site"
        )
    return CatalogueSiteNote(
        name=readout.name,
        is_transition_state=readout.is_transition_state,
        endpoint=readout.endpoint,
        detail="; ".join(parts) + ".",
        # A Hessian under way is not asked for again.
        hessian_tested=(
            readout.hessian.has_result or readout.hessian.disposition is OwnerDisposition.ACTIVE
        ),
        reclassify_refusal=readout.reclassify_refusal,
        reclassify_stales_hop=readout.reclassify_stales_hop,
    )
