"""What the Energy Barriers step card says about one hop, built from the hop's projection.

:func:`hop_card_model` turns an
:class:`~mufinder.services.energy_barrier_hops.EnergyBarrierHopProjection` and
the hop's row in the ``Hops`` table into the
:class:`~mufinder.app.energy_barriers_hop_card.HopCardModel` the card shows. It
reads only: the wording claims no more than the records show. A direct energy
difference from a linked transition state does not show that the saddle joins
the two sites, and a band's highest sampled image is not a located saddle.

The controller supplies what the projection does not carry: the row's NEB
status, task farms, configuration and peak-promotion rule
(:class:`~mufinder.app.energy_barriers_widget.EnergyBarrierSourceRow`), and
today's rules for the linked transition state's actions
(:class:`HopSaddleActions`).
"""

from __future__ import annotations

from dataclasses import dataclass

from mufinder.app.energy_barriers_hop_card import HopCardAction, HopCardLine, HopCardModel
from mufinder.app.energy_barriers_widget import EnergyBarrierSourceRow, row_can_choose_saddle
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
from mufinder.services.energy_barrier_hops import (
    EnergyBarrierHopProjection,
    HopBarrierEnergies,
    SavedTransitionStateReadout,
)
from mufinder.services.quantum_results import (
    PHONON_SCOPE_MUON_ONLY,
    WARNING_MARK,
    HessianVerdictKind,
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


#: Why a transition state a running NEB job uses cannot be reclassified or removed.
HELD_BY_RUNNING_NEB_TOOLTIP = (
    "Wait for the NEB job to finish before reclassifying or removing its transition state."
)


@dataclass(frozen=True, slots=True)
class HopSaddleActions:
    """Today's rules for the linked transition state's actions, and its relaxation's wording."""

    relaxation_text: str = ""
    can_stage: bool = False
    can_nudge: bool = False
    can_mark: bool = False
    #: The transition state seeds or is linked to a hop whose NEB job is active, so
    #: nothing may reclassify or remove it until that job ends.
    held_by_running_neb: bool = False
    #: Extra lines under the Saddle Hessian line (an imaginary mode's angle to the hop).
    hessian_notes: tuple[str, ...] = ()


def hop_card_model(
    projection: EnergyBarrierHopProjection,
    row: EnergyBarrierSourceRow | None,
    *,
    row_status: str,
    saddle: HopSaddleActions,
    band_notes: tuple[str, ...] = (),
) -> HopCardModel:
    """Build the step card for ``projection``.

    ``row_status`` is the status the run, cancel and inspect rules read for
    the row (``stale`` for a stale row). ``band_notes`` are extra lines for
    the Band line.
    """

    p = projection
    frozen = p.is_stale or p.is_result_only
    lines: dict[str, HopCardLine] = {}
    actions: dict[str, HopCardAction] = {}

    can_relink = row is not None and row_can_choose_saddle(row)
    # Each caveat shows once on the card, on the first line that has it.
    shown: set[str] = set()
    _direct_route(p, saddle, frozen, can_relink, lines, actions, shown)
    _neb_route(p, row, row_status, frozen, band_notes, lines, actions, shown)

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
    elif p.is_stale:
        subheading += f"\nStale: {p.stale_reason}"
    return HopCardModel(
        key=p.key,
        heading=p.name or p.key,
        subheading=subheading.strip(),
        lines=lines,
        actions=actions,
    )


def _direct_route(
    p: EnergyBarrierHopProjection,
    saddle: HopSaddleActions,
    frozen: bool,
    can_relink: bool,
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
    if readout is not None and not link.stale_reason:
        lines["relaxation"] = _relaxation_line(readout, saddle.relaxation_text)
        actions["stage_relaxation"] = HopCardAction(
            visible=not frozen and saddle.can_stage,
            tooltip="Stage this transition state in Muon Sites > Relaxations.",
        )
        lines["hessian"] = _hessian_line(readout, saddle.hessian_notes)
        phonon_active = readout.phonon_job_state is JobStatus.ACTIVE
        actions["run_hessian"] = HopCardAction(
            visible=not frozen and not phonon_active,
            tooltip=(
                "Run a muon-only Hessian on this relaxed transition state to classify its modes."
                if readout.is_relaxed
                else "Run a muon-only Hessian pre-screen on this unrelaxed transition state."
            ),
        )
        actions["open_modes"] = HopCardAction(
            visible=readout.phonon_result_id is not None,
            tooltip="Open the phonon mode analysis for this transition state.",
        )
        actions["nudge"] = HopCardAction(
            visible=not frozen and saddle.can_nudge,
            tooltip="Displace this transition state along a transverse imaginary mode to step "
            "off the ridge.",
        )
        actions["mark_stopping"] = HopCardAction(
            visible=not frozen and saddle.can_mark,
            enabled=not saddle.held_by_running_neb,
            tooltip=(
                HELD_BY_RUNNING_NEB_TOOLTIP
                if saddle.held_by_running_neb
                else "Reclassify this relaxed transition state as a stopping site."
            ),
        )

    direct = p.direct
    if direct is not None and direct.comparable and direct.forward_eV is not None:
        status, details = _energy_lines(direct, shown)
        lines["result"] = HopCardLine(status=status, details=(*details, DIRECT_RESULT_TEXT))
    elif direct is not None and (direct.caveats or direct.notes):
        lines["result"] = HopCardLine(
            status="No comparable energy difference",
            details=_once((*direct.caveats, *direct.notes), shown),
            tone="warning",
        )
    elif not link.is_auto:
        lines["result"] = HopCardLine(status="No energy difference yet", tone="muted")


def _relaxation_line(readout: SavedTransitionStateReadout, relaxation_text: str) -> HopCardLine:
    status = relaxation_text or readout.relaxation_status or "unrelaxed"
    tone = "" if readout.is_relaxed else f"job:{readout.relaxation_status}"
    details: list[str] = []
    force = readout.muon_force_eV_per_A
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
    return HopCardLine(status=status, details=tuple(details), tone=tone)


def _hessian_line(readout: SavedTransitionStateReadout, notes: tuple[str, ...]) -> HopCardLine:
    assessment = readout.hessian
    if assessment is None:
        if readout.phonon_job_state in (JobStatus.ACTIVE, JobStatus.ENDED):
            return HopCardLine(
                status=readout.phonon_job_status,
                details=notes,
                tone=f"job:{readout.phonon_job_status}",
            )
        return HopCardLine(status="not run", details=notes, tone="muted")
    verdict = assessment.verdict
    zpe_state = assessment.source_state
    zpe_mark = (
        "earlier"
        if zpe_state is PhononZpeSource.EARLIER
        else ("unconfirmed" if zpe_state is PhononZpeSource.UNCONFIRMED else "")
    )
    if (
        verdict.kind is HessianVerdictKind.FIRST_ORDER_SADDLE
        and verdict.phonon_scope == PHONON_SCOPE_MUON_ONLY
    ):
        status = MUON_ONLY_FIRST_ORDER_TEXT
    elif verdict.kind is HessianVerdictKind.UNRELAXED_ESTIMATE:
        status = f"Pre-screen: {verdict.label}"
    else:
        status = verdict.label
    if zpe_mark:
        status = f"{status} ({zpe_mark} geometry)"
    details = [verdict.detail] if verdict.detail else []
    if readout.zpe_eV is not None:
        zpe = f"ZPE {round(readout.zpe_eV * MEV_PER_EV):d} meV"
        details.append(f"{zpe} ({zpe_mark} geometry)" if zpe_mark else zpe)
    details.extend(notes)
    warning = bool(verdict.is_warning or zpe_mark or WARNING_MARK in status)
    return HopCardLine(status=status, details=tuple(details), tone="warning" if warning else "")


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
    row: EnergyBarrierSourceRow | None,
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
    status_word = (row.status if row is not None else p.neb_job_status).strip()
    can_choose = row is not None and row_can_choose_saddle(row)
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

    stale = row is not None and (row.stale or row.saddle_stale)
    band_details: list[str] = []
    # A band whose hop is gone shows its farms only when its settings were kept.
    farms = (
        f"Farms: {row.farms}"
        if row is not None and row.farms and (not p.is_result_only or row.configured)
        else ""
    )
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
        status=status_word or "not run", details=tuple(band_details), tone=tone
    )

    lowered = row_status.strip().lower()
    can_run = not frozen and row_status_can_run(lowered)
    configured = bool(row is not None and row.configured)
    locked = not stale and workflow_row_is_locked(status_word)
    actions["configure"] = HopCardAction(
        visible=not frozen and row is not None,
        text="Configured…" if configured or locked else "Configure…",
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
        visible=bool(row is not None and row.can_promote_peak),
        tooltip="Save this completed NEB band's interior peak image as a transition state in "
        "the Site catalogue.",
    )
