"""Interactive 3D symmetry-element and transition-state explorer widget.

Purely view-model driven and signal-only: callers push the host/supercell
structure, candidate hops, optional UEP potential field, and saved transition
state rows into :class:`TransitionStateExplorerWidget`, and react to its
signals without the widget mutating project or service state directly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
import threading
from typing import Any

from matplotlib.axes import Axes
import numpy as np
from PySide6.QtCore import QEvent, QRect, QSignalBlocker, QSize, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices, QFont, QFontMetrics
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import workflow_table_utils
from mufinder.app.atomic_structure_viewer import AtomicStructureViewer
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.eliding_label import ElidingComboBox, ElidingLabel
from mufinder.app.icons import disclosure_icon
from mufinder.app.plot_canvas import PlotFrame, create_plot_canvas
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.theme import (
    SPACING,
    card_margins,
    current_palette,
    form_spacing,
    is_theme_change_event,
    make_empty_state_label,
    plot_series_colours,
    plot_text_sizes,
    status_brush,
    structure_overlay_colours,
    style_hint_text,
    style_inline_group,
    style_link_button,
    style_plot_axes,
    style_plot_legend,
    style_slider,
    style_verdict_card,
)
from mufinder.app.workflow_table_utils import (
    NO_VALUE_TEXT,
    bind_delete_shortcuts,
    create_workflow_table,
    distribute_spare_column_width,
    fit_table_height_to_rows,
    set_header_tooltips,
    set_workflow_table_item,
    table_natural_width,
)
from mufinder.app.wrapping_layout import WrappingRowLayout
from mufinder.branding import DOCUMENTATION_URL
from mufinder.domain.constants import MEV_PER_EV
from mufinder.domain.models import Structure
from mufinder.domain.text import listed, plural
from mufinder.science.energy_barriers import (
    CatalogueMatch,
    EnergyBarrierError,
    HopProfile,
    TS_CANDIDATE_CLEARANCE_FLOOR_ANG,
    HopSymmetry,
    LocusEvaluation,
    PositionSymmetry,
    SITE_IMAGE_MATCH_TOLERANCE_ANG,
    TransitionStateCandidate,
    THROUGH_BOTH_VERDICTS,
    ZERO_ALONG_HOP_VERDICTS,
    clip_plane_to_cell_mesh,
    distance_to_hop_segment_ang,
    evaluate_locus_position,
    hop_clearance_profile,
    hop_uep_profile,
    snap_locus_to_max_clearance,
    snap_locus_to_uep_optimum,
    unwrapped_hop_endpoints,
)
from mufinder.science.lattice import (
    lattice_matrix,
    shortest_translation_length,
)
from mufinder.science.site_symmetry import Exclusion, OperationKind, SiteJudgement, SiteVerdict
from mufinder.science.uep import UepField
from mufinder.services.quantum_results import HessianVerdictKind, WARNING_MARK

_SLIDER_RESOLUTION = 1000
_PROFILE_SAMPLE_POINTS = 51
_HOP_COMBO_MIN_CHARACTERS = 18
_ENDPOINT_OVERLAY_RADIUS = 0.28
_SADDLE_OVERLAY_RADIUS = 0.32
_HOP_ARROW_WIDTH = 6.0
_AXIS_LINE_WIDTH = 4.0
_PLANE_BORDER_WIDTH = 2.0
_PLANE_SURFACE_ALPHA = 0.24
_PLANE_BORDER_ALPHA = 0.55
_MIN_SAVED_ROWS = 2
_MAX_SAVED_ROWS = 4
_CANDIDATES_PANE_MAX_MIN_WIDTH = 420
_UEP_PROFILE_DEBOUNCE_MS = 35
#: A moved position's Wyckoff label is looked up once a drag has paused this long (ms).
_LABEL_DEBOUNCE_MS = 150
_WORKER_POLL_INTERVAL_MS = 15
_UEP_CACHE_MAX_SIZE = 64
_SNAP_UEP_LABEL = "Snap to UEP"
#: The UEP named as a quantity: the potential of the frozen pristine host.
_UEP_QUANTITY_LABEL = "UEP (frozen host)"
_UEP_LEGEND_LABEL = "ΔUEP (frozen host, meV)"
_SNAP_UEP_BUSY_LABEL = "Snapping to UEP…"

_CONFIRMED_SADDLE_VERDICTS = frozenset(
    {
        HessianVerdictKind.FIRST_ORDER_SADDLE.value,
        HessianVerdictKind.HIGHER_ORDER_SADDLE.value,
    }
)

#: When Nudge off ridge… is available: the rule is ``saved_transition_state_actions``'.
NUDGE_UNAVAILABLE_TOOLTIP = (
    "Needs a current Hessian with its mode file and 2 or more unstable muon modes."
)

#: The angle at a candidate between the directions to the hop's two sites.
PATH_BEND_HEADER = "Path bend"
PATH_BEND_TOOLTIP = "Angle at the candidate between the two sites (180° is straight)."

#: The long headers wrap, so the table stays narrow beside the viewer.
_CANDIDATE_HEADERS = (
    "Candidate",
    "Symmetry",
    "Distance to\nstraight hop (Å)",
    "Clearance\n(Å)",
    PATH_BEND_HEADER,
)
_CANDIDATE_HEADER_TOOLTIPS = {
    "Candidate": "Symmetry label or geometric source of the candidate transition state.",
    "Symmetry": (
        "What the candidate's site symmetry, in the pristine host, says about it as a "
        "saddle between the two selected sites."
    ),
    "Distance to\nstraight hop (Å)": (
        "Distance in Å from the candidate to the straight hop between the two sites."
    ),
    "Clearance\n(Å)": "Distance from the candidate muon position to the nearest host atom in Å.",
    PATH_BEND_HEADER: PATH_BEND_TOOLTIP,
}
_DISTANCE_COLUMN = 2
#: The Symmetry column's narrowest width, for a small window: a verdict cut short there
#: is whole on the card under the table and in the cell's tooltip.
_SYMMETRY_COLUMN_FLOOR_TEXT = "Exch…"
_CLEARANCE_COLUMN = 3
_BEND_COLUMN = 4

#: The model the verdicts rest on, stated once at the top of the explorer.
MODEL_TEXT = (
    "Symmetry predictions use the pristine host and the selected site images. "
    "Host relaxation can lower this symmetry."
)


def model_text(symmetry_label: str) -> str:
    """The model line, naming which operations the hop's search used once it is known."""

    if not symmetry_label:
        return MODEL_TEXT
    return (
        f"Symmetry predictions use the pristine host's {symmetry_label} and the selected "
        "site images. Host relaxation can lower this symmetry."
    )


#: The user-guide section that explains the verdicts.
CANDIDATES_JUDGED_URL = (
    f"{DOCUMENTATION_URL}user_guide/energy_barriers.html#how-candidates-are-judged"
)
CANDIDATES_JUDGED_TEXT = "How candidates are judged"

#: The Symmetry column, by verdict.
VERDICT_TEXT = {
    SiteVerdict.ZERO_FORCE_AT_MIDPOINT: "Zero force at midpoint",
    SiteVerdict.EXCHANGE_AXIS: "Exchange axis",
    SiteVerdict.EXCHANGE_PLANE: "Exchange plane",
    SiteVerdict.LINE_THROUGH_BOTH_SITES: "Line through both sites",
    SiteVerdict.PLANE_THROUGH_BOTH_SITES: "Plane through both sites",
    SiteVerdict.NOT_A_DIRECT_SADDLE: "Not a direct saddle",
    SiteVerdict.GEOMETRIC_SEED: "Geometric seed",
    SiteVerdict.SYMMETRY_UNDETERMINED: "Symmetry undetermined",
}
#: What each verdict says, for the selected row's card and the Symmetry cell's tooltip.
VERDICT_SENTENCE = {
    SiteVerdict.ZERO_FORCE_AT_MIDPOINT: (
        "Symmetry makes the muon force zero here in all directions. Check the muon modes "
        "with the host fixed."
    ),
    SiteVerdict.EXCHANGE_AXIS: (
        "A rotation about this axis swaps the sites. The force along the straight hop is "
        "zero everywhere on the axis."
    ),
    SiteVerdict.EXCHANGE_PLANE: (
        "This mirror swaps the sites. The force along the straight hop is zero throughout "
        "the plane."
    ),
    SiteVerdict.LINE_THROUGH_BOTH_SITES: (
        "Both sites lie on this line. The transverse force vanishes. Scan between the sites "
        "for possible barriers."
    ),
    SiteVerdict.PLANE_THROUGH_BOTH_SITES: (
        "Both sites lie in this plane. The normal force vanishes. An in-plane band tests one "
        "possible route."
    ),
    SiteVerdict.GEOMETRIC_SEED: "Only the identity fixes this position.",
    SiteVerdict.SYMMETRY_UNDETERMINED: (
        "The site symmetry could not be established at the working tolerance."
    ),
}
PAIR_MOVED_SENTENCE = (
    "{operation} maps these sites to a different pair. An ordinary saddle here cannot "
    "descend directly to both selected sites."
)
ON_SITE_SENTENCE = "This position coincides with the {endpoint} site."
BEYOND_AN_ENDPOINT_SENTENCE = "Both sites lie on the same side of this point on the symmetry line."
ZERO_FORCE_SENTENCE = "Symmetry makes the muon force zero here in all directions."
ZERO_ALONG_HOP_SENTENCE = "The force along the straight hop is zero here."
THROUGH_BOTH_NOTE = "It also lies on a {kind} through both sites."
#: The verdict card's left bar, by verdict: a constraint, a seed, or a caution.
_VERDICT_TONE = {
    SiteVerdict.ZERO_FORCE_AT_MIDPOINT: "constraint",
    SiteVerdict.EXCHANGE_AXIS: "constraint",
    SiteVerdict.EXCHANGE_PLANE: "constraint",
    SiteVerdict.LINE_THROUGH_BOTH_SITES: "constraint",
    SiteVerdict.PLANE_THROUGH_BOTH_SITES: "constraint",
    SiteVerdict.GEOMETRIC_SEED: "muted",
    SiteVerdict.NOT_A_DIRECT_SADDLE: "warning",
    SiteVerdict.SYMMETRY_UNDETERMINED: "warning",
}
_ORDER_WORDS = {2: "twofold", 3: "threefold", 4: "fourfold", 6: "sixfold"}
#: The line above a hop's candidates, by what the site symmetry of its sampled
#: positions found; none in mixed cases.
HOP_SYMMETRY_TEXT = {
    HopSymmetry.IDENTITY_ONLY: "Only the identity was found at the sampled positions.",
    HopSymmetry.UNDETERMINED: "Symmetry could not be determined.",
}
ZERO_ALONG_HOP_COUNT_TEXT = "{count} zero force along the straight hop by symmetry."
THROUGH_BOTH_COUNT_TEXT = "{count} on a line or plane through both sites."
_HOP_SYMMETRY_TOOLTIP = {
    HopSymmetry.CONSTRAINED: (
        "Counted over the positions MuFinder sampled for this hop, in the pristine host. "
        "Positions that cannot be a direct saddle are not counted."
    ),
    HopSymmetry.IDENTITY_ONLY: (
        "No operation of the pristine host other than the identity fixes any position "
        "MuFinder sampled for this hop."
    ),
    HopSymmetry.UNDETERMINED: (
        "The host's symmetry could not be detected, so no candidate's site symmetry is known."
    ),
}
DETAILS_TOGGLE_TEXT = "Details ({count})"
#: A candidate under the clearance floor: its Clearance cell's tooltip and a note on
#: its verdict. It stays in the list and can be selected.
TOO_CLOSE_TEXT = f"Closer than {TS_CANDIDATE_CLEARANCE_FLOOR_ANG:g} Å to a host atom: ranked last."
#: The live clearance is under the floor, but discovery's clearance was not.
LIVE_TOO_CLOSE_TEXT = f"Closer than {TS_CANDIDATE_CLEARANCE_FLOOR_ANG:g} Å to a host atom."
#: Discovery ranked the candidate last, but its live clearance is over the floor.
RANKED_LAST_TEXT = (
    f"Ranked last: discovery measured it closer than "
    f"{TS_CANDIDATE_CLEARANCE_FLOOR_ANG:g} Å to a host atom."
)


def clearance_floor_note(candidate: TransitionStateCandidate, live_below: bool | None) -> str:
    """What the clearance floor says of a row: its ranking, and the live clearance shown.

    ``live_below`` is whether the live clearance in the row is under the floor, or
    ``None`` while the row shows discovery's clearance.
    """

    ranked_last = candidate.below_clearance_floor
    if live_below is None or live_below == ranked_last:
        return TOO_CLOSE_TEXT if ranked_last else ""
    return LIVE_TOO_CLOSE_TEXT if live_below else RANKED_LAST_TEXT


@dataclass(frozen=True, slots=True)
class CatalogueSiteNote:
    """What the chooser says of a catalogued site a candidate matches, worded by the page.

    ``name`` is the site's name in the Site catalogue; ``endpoint`` is
    ``"initial"``, ``"final"`` or ``"both"`` for the hop's own site, else ``""``.
    ``detail`` is one sentence for the tooltip (kind, charge state, relaxation,
    muon Hessian and any comparable energy). ``hessian_tested`` is whether the site
    has a muon Hessian result or one under way. ``reclassify_refusal`` is why a
    stopping site cannot be reclassified as a transition state now, ``""`` when it can;
    ``reclassify_stales_hop`` whether reclassifying it takes the hop shown stale.
    """

    name: str
    is_transition_state: bool = False
    endpoint: str = ""
    detail: str = ""
    hessian_tested: bool = False
    reclassify_refusal: str = ""
    reclassify_stales_hop: bool = False


#: A catalogued site at a candidate, in the tooltips: what it is, then how close.
CATALOGUE_MATCH_SENTENCE = "{what} is within {distance} Å of here."
#: The same for a symmetry copy of one of the hop's own sites, with the candidate's
#: distance from the straight hop.
ENDPOINT_COPY_MATCH_SENTENCE = (
    "A symmetry copy of the {endpoint} is within {distance} Å of here, {hop} Å from the "
    "straight hop."
)
#: Further catalogued sites at the same candidate, all named in the tooltip.
MORE_CATALOGUE_MATCHES_SENTENCE = (
    f"{{count}} within {SITE_IMAGE_MATCH_TOLERANCE_ANG:g} Å of here too."
)
#: A match on an exchange element whose site has no muon Hessian result.
UNTESTED_EXCHANGE_MATCH_SENTENCE = "It may be a saddle: run a muon Hessian."
_ENDPOINT_SITE_WORDS = {"initial": "initial site", "final": "final site", "both": "hop's site"}


def _distance_within(distance_ang: float) -> str:
    """A distance rounded up to the hundredth, so "within" it stays true."""

    return f"{max(math.ceil(distance_ang * 100.0 - 1e-9), 1) / 100.0:.2f}"


def _catalogue_site_words(note: CatalogueSiteNote) -> str:
    kind = "catalogued transition state" if note.is_transition_state else "catalogued stopping site"
    return f"{kind} '{note.name}'"


#: The card's one note on a catalogued site at a candidate: always within 0.1 Å of it.
CATALOGUE_CARD_NOTE = "{what} '{{name}}' is here."
#: The same for one of the hop's own sites.
ENDPOINT_CARD_NOTE = "{what} is here."


def catalogue_card_note(
    candidate: TransitionStateCandidate, sites: Mapping[str, CatalogueSiteNote]
) -> tuple[str, str] | None:
    """The card's short note on the nearest catalogued site at ``candidate``, or ``None``.

    Returns the note with ``{name}`` where the site's name goes, and the name, so the
    card can elide the name to keep within its lines. The distance, further sites and
    the Hessian prompt are in the tooltip (:func:`catalogue_match_note`).
    """

    matches = [
        match
        for match in candidate.catalogue_matches
        if match.key in sites and not (candidate.on_endpoint and sites[match.key].endpoint)
    ]
    if not matches:
        return None
    first = matches[0]
    note = sites[first.key]
    endpoint = _ENDPOINT_SITE_WORDS.get(note.endpoint, "")
    if endpoint:
        what = f"a symmetry copy of the {endpoint}" if first.symmetry_copy else f"the {endpoint}"
        return ENDPOINT_CARD_NOTE.format(what=what[:1].upper() + what[1:]), ""
    kind = "catalogued transition state" if note.is_transition_state else "catalogued stopping site"
    what = f"a symmetry copy of {kind}" if first.symmetry_copy else kind
    return CATALOGUE_CARD_NOTE.format(what=what[:1].upper() + what[1:]), note.name


def catalogue_match_note(
    candidate: TransitionStateCandidate, sites: Mapping[str, CatalogueSiteNote]
) -> str:
    """What the tooltips say of the catalogued sites at ``candidate``; ``""`` for none.

    The card says less (:func:`catalogue_card_note`).

    The nearest site is named with its distance; a symmetry copy of one of the hop's
    own sites also gives the candidate's distance from the straight hop. Further
    matches are counted (the tooltip names them). A match on an exchange element whose
    site has no muon Hessian result says it may be a saddle. A position match is all
    this says: nothing about the energy here or a route.
    """

    matches = [
        match
        for match in candidate.catalogue_matches
        if match.key in sites
        # On an endpoint the verdict already says so: the hop's own sites add nothing.
        and not (candidate.on_endpoint and sites[match.key].endpoint)
    ]
    if not matches:
        return ""
    first = matches[0]
    note = sites[first.key]
    distance = _distance_within(first.distance_ang)
    endpoint = _ENDPOINT_SITE_WORDS.get(note.endpoint, "")
    if endpoint and first.symmetry_copy and candidate.hop_distance_ang is not None:
        sentences = [
            ENDPOINT_COPY_MATCH_SENTENCE.format(
                endpoint=endpoint, distance=distance, hop=f"{candidate.hop_distance_ang:.2f}"
            )
        ]
    else:
        if endpoint:
            what = f"the {endpoint}"
        else:
            what = _catalogue_site_words(note)
        if first.symmetry_copy:
            what = f"a symmetry copy of {what}"
        sentences = [
            CATALOGUE_MATCH_SENTENCE.format(what=what[:1].upper() + what[1:], distance=distance)
        ]
    if len(matches) > 1:
        sentences.append(
            MORE_CATALOGUE_MATCHES_SENTENCE.format(
                count=plural(
                    len(matches) - 1, "more catalogued site is", "more catalogued sites are"
                )
            )
        )
    if candidate.verdict in ZERO_ALONG_HOP_VERDICTS and any(
        not sites[match.key].hessian_tested for match in matches
    ):
        sentences.append(UNTESTED_EXCHANGE_MATCH_SENTENCE)
    return " ".join(sentences)


def _match_place(match: CatalogueMatch) -> str:
    """Which image of the site is at the candidate, and how far, rounded to 0.01 Å."""

    if match.symmetry_copy:
        return f"a symmetry copy, {match.distance_ang:.2f} Å away"
    if match.distance_ang < 0.005:
        return "at its own position"
    return f"its own position, {match.distance_ang:.2f} Å away"


def catalogue_match_details(
    candidate: TransitionStateCandidate, sites: Mapping[str, CatalogueSiteNote]
) -> str:
    """Every catalogued site at ``candidate``, a sentence each, for the row's tooltip."""

    lines = []
    for match in candidate.catalogue_matches:
        note = sites.get(match.key)
        if note is None:
            continue
        lines.append(f"'{note.name}' ({_match_place(match)}): {note.detail}")
    return "\n".join(lines)


#: The ``Saved transition states`` action that reclassifies a catalogued stopping site
#: at the selected candidate as a transition state.
RECLASSIFY_SITE_TEXT = "Reclassify site as transition state…"
#: Its tooltip when it can: what it acts on, and how the result is linked.
RECLASSIFY_SITE_TOOLTIP = (
    "Reclassify catalogued stopping site '{name}', {where} the candidate selected above, as a "
    "transition state. It is then listed below; link it with 'Link to this hop'."
)
#: Where the site is, in that tooltip: its own position, or a symmetry copy of it.
_RECLASSIFY_WHERE = {False: "at", True: "a symmetry copy of which is at"}
#: The same for one of the hop's own sites, then what becomes of the hop.
RECLASSIFY_ENDPOINT_TOOLTIP = (
    "Reclassify the {endpoint}, '{name}', at the candidate selected above, as a transition "
    "state. {hop}"
)
RECLASSIFY_ENDPOINT_STALE_TEXT = "This hop then goes stale."
RECLASSIFY_ENDPOINT_KEPT_TEXT = "This hop keeps its NEB job and its status."
#: Why it cannot, one sentence each.
RECLASSIFY_NO_SITE_TEXT = "The candidate selected above has no catalogued stopping site at it."
RECLASSIFY_MOVED_TEXT = (
    "The candidate selected above has been moved: only the position it was found at is "
    "matched with the Site catalogue."
)
RECLASSIFY_ALREADY_TEXT = (
    "Catalogued site '{name}' at the candidate selected above is already a transition state."
)
RECLASSIFY_HOP_NOT_VALID_TEXT = "This hop is not valid, so it has no candidate to reclassify."


@dataclass(frozen=True, slots=True)
class ReclassifySiteOffer:
    """What ``Reclassify site as transition state…`` offers for the selected candidate.

    ``site_key`` is the catalogued stopping site it acts on, ``""`` when it cannot
    act; ``tooltip`` says what it does or why it cannot.
    """

    site_key: str
    tooltip: str

    @property
    def enabled(self) -> bool:
        return bool(self.site_key)


def reclassify_site_offer(
    state: ExplorerCandidateState | None,
    sites: Mapping[str, CatalogueSiteNote],
    *,
    hop_not_valid: bool = False,
) -> ReclassifySiteOffer:
    """Which catalogued stopping site at the selected candidate can become a transition state.

    The candidate's matches are taken as the card takes them (the hop's own sites
    left out on an endpoint), and the first stopping site among them is the one
    offered. A moved candidate offers none, since only the position discovery found
    is matched; nor does a hop that is not valid.
    """

    if hop_not_valid:
        return ReclassifySiteOffer("", RECLASSIFY_HOP_NOT_VALID_TEXT)
    if state is None:
        return ReclassifySiteOffer("", RECLASSIFY_NO_SITE_TEXT)
    candidate = state.candidate
    matches = [
        match
        for match in candidate.catalogue_matches
        if match.key in sites and not (candidate.on_endpoint and sites[match.key].endpoint)
    ]
    if not matches:
        return ReclassifySiteOffer("", RECLASSIFY_NO_SITE_TEXT)
    if _state_moved(state):
        return ReclassifySiteOffer("", RECLASSIFY_MOVED_TEXT)
    stopping = [match for match in matches if not sites[match.key].is_transition_state]
    if not stopping:
        return ReclassifySiteOffer(
            "", RECLASSIFY_ALREADY_TEXT.format(name=sites[matches[0].key].name)
        )
    key = stopping[0].key
    note = sites[key]
    if note.reclassify_refusal:
        return ReclassifySiteOffer("", note.reclassify_refusal)
    endpoint = _ENDPOINT_SITE_WORDS.get(note.endpoint, "")
    if endpoint:
        return ReclassifySiteOffer(
            key,
            RECLASSIFY_ENDPOINT_TOOLTIP.format(
                endpoint=endpoint,
                name=note.name,
                hop=(
                    RECLASSIFY_ENDPOINT_STALE_TEXT
                    if note.reclassify_stales_hop
                    else RECLASSIFY_ENDPOINT_KEPT_TEXT
                ),
            ),
        )
    where = _RECLASSIFY_WHERE[stopping[0].symmetry_copy]
    return ReclassifySiteOffer(key, RECLASSIFY_SITE_TOOLTIP.format(where=where, name=note.name))


_METHOD_WORDS = {
    "symmetry_locus": "symmetry locus",
    "wyckoff": "Wyckoff position",
    "voronoi_aperture": "Voronoi aperture",
    "idpp_midpoint": "IDPP midpoint",
    "catalogue_site": "catalogued site",
}
_IDPP_FALLBACK_WORDS = "linear midpoint (IDPP fell back)"

_SAVED_HEADERS = (
    "Transition state",
    "Locus",
    "Relaxation",
    "ΔE (meV)",
    "|F_μ| (eV/Å)",
    "Hessian",
    "ZPE (meV)",
)
_SAVED_HEADER_TOOLTIPS = {
    "Transition state": "Saved transition-state record name from the Site catalogue.",
    "Locus": "Symmetry subspace recorded when the transition state was saved.",
    "Relaxation": "Constrained relaxation status and supercell size.",
    "ΔE (meV)": "Energy difference relative to the reference endpoint in meV.",
    "|F_μ| (eV/Å)": "Pre-constraint residual force magnitude on the muon in eV/Å.",
    "Hessian": "Gamma-point Hessian: count of unstable modes.",
    "ZPE (meV)": "Harmonic zero-point energy of the positive muon modes in meV.",
}

_EMPTY_HOPS_MESSAGE = (
    "No hops yet. Choose Add hops… on the Energy Barriers page to explore "
    "symmetry-guided transition states."
)
_EMPTY_CANDIDATES_MESSAGE = "No candidate transition-state loci are available for this hop."
_DISCOVERING_CANDIDATES_MESSAGE = "Discovering symmetry loci for this hop…"
_DISCOVERY_FAILED_MESSAGE = "Could not discover symmetry loci for this hop: {reason}"
_EMPTY_SAVED_MESSAGE = (
    "No transition states saved yet. Select a candidate locus above and click "
    "'Save transition state'."
)


@dataclass(frozen=True, slots=True)
class ExplorerHopOption:
    """One hop selectable in the Transition State Explorer."""

    key: str
    label: str
    start_fractional: tuple[float, float, float]
    end_fractional: tuple[float, float, float]
    length_ang: float | None = None
    structure: Structure | None = None
    candidates: tuple[TransitionStateCandidate, ...] = ()
    uep_field: UepField | None = None
    #: Why the UEP is not offered for this hop; ``""`` when it is or there is none.
    uep_unavailable: str = ""
    #: What the hop's symmetry search found, once its candidates are discovered.
    hop_symmetry: HopSymmetry | None = None
    #: Which operations the search used, once its candidates are discovered.
    symmetry_label: str = ""
    #: The catalogued sites the hop's candidates match, by key, as the page words them.
    catalogue_sites: Mapping[str, CatalogueSiteNote] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExplorerCandidateState:
    """Current evaluated state of the active transition-state candidate."""

    hop_key: str
    candidate_index: int
    candidate: TransitionStateCandidate
    locus_coordinates_ang: tuple[float, ...]
    fractional_position: tuple[float, float, float]
    unwrapped_fractional_position: tuple[float, float, float]
    cartesian_position_ang: tuple[float, float, float]
    clearance_ang: float
    uep_potential_ev: float | None
    hop_angle_deg: float | None
    path_length_ang: float | None
    reaction_coordinate: float | None
    lateral_offset_ang: float | None
    #: The site symmetry where the user moved the candidate; ``None`` where it was found.
    position_symmetry: PositionSymmetry | None = None

    @property
    def site(self) -> SiteJudgement | None:
        """The verdict and its facts at this position."""

        if self.position_symmetry is not None:
            return self.position_symmetry.site
        return self.candidate.site

    @property
    def displayed_candidate(self) -> TransitionStateCandidate:
        """The candidate at this position, with its Wyckoff label, for its name."""

        if self.position_symmetry is None:
            return self.candidate
        return replace(
            self.candidate,
            fractional_position=self.fractional_position,
            unwrapped_fractional_position=self.unwrapped_fractional_position,
            cartesian_position_ang=self.cartesian_position_ang,
            wyckoff_label=self.position_symmetry.wyckoff_label,
            site_symmetry_symbol=self.position_symmetry.site_symmetry_symbol,
        )


@dataclass(frozen=True, slots=True)
class TransitionStateSavePayload:
    """Immutable payload emitted when the user saves a transition state."""

    hop_key: str
    fractional_position: tuple[float, float, float]
    unwrapped_fractional_position: tuple[float, float, float]
    cartesian_position_ang: tuple[float, float, float]
    start_fractional: tuple[float, float, float]
    end_fractional: tuple[float, float, float]
    locus_dimension: int
    symmetry_constraint_count: int
    constraint_normals_cartesian: tuple[tuple[float, float, float], ...]
    wyckoff_label: str
    site_symmetry_symbol: str | None
    source: str
    clearance_ang: float
    uep_potential_ev: float | None
    hop_angle_deg: float | None
    #: ``None`` when the site symmetry at a moved position could not be established.
    exchanges_endpoints: bool | None
    stabilizer_order: int | None
    locus_coordinates_ang: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SavedTransitionStateRow:
    """One row in the compact ``Saved transition states`` handoff table."""

    site_id: str
    label: str
    locus: str
    relaxation: str = "unrelaxed"
    delta_energy_mev: str = NO_VALUE_TEXT
    muon_force_ev_per_a: str = NO_VALUE_TEXT
    hessian: str = NO_VALUE_TEXT
    zpe_mev: str = NO_VALUE_TEXT
    is_relaxed: bool = False
    is_converged_neb_peak: bool = False
    can_stage_relaxation: bool | None = None
    has_completed_hessian: bool = False
    hessian_verdict_kind: str = ""
    can_mark_as_stopping_site: bool | None = None
    can_nudge_off_ridge: bool | None = None
    hessian_is_warning: bool | None = None
    tooltip: str = ""
    #: Why the record may not be reclassified or removed now (a running NEB job uses it).
    held_reason: str = ""
    #: Why ``Stage relaxation`` is unavailable (already relaxed, or already staged).
    stage_unavailable_reason: str = ""

    @property
    def effective_can_stage_relaxation(self) -> bool:
        if self.can_stage_relaxation is not None:
            return bool(self.can_stage_relaxation)
        return not self.is_relaxed

    @property
    def effective_can_mark_as_stopping_site(self) -> bool:
        if self.can_mark_as_stopping_site is not None:
            return bool(self.can_mark_as_stopping_site)
        return bool(self.is_relaxed) and self.hessian_verdict_kind not in _CONFIRMED_SADDLE_VERDICTS

    @property
    def effective_can_nudge_off_ridge(self) -> bool:
        if self.can_nudge_off_ridge is not None:
            return bool(self.can_nudge_off_ridge)
        return self.hessian_verdict_kind == HessianVerdictKind.HIGHER_ORDER_SADDLE.value

    @property
    def effective_hessian_is_warning(self) -> bool:
        if self.hessian_is_warning is not None:
            return bool(self.hessian_is_warning)
        return WARNING_MARK in self.hessian


def _format_frac_component(value: float) -> str:
    snapped = 0.0 if abs(value) < 1e-6 else float(value)
    common_fractions = (
        (0.0, "0"),
        (0.25, "¼"),
        (1.0 / 3.0, "⅓"),
        (0.5, "½"),
        (2.0 / 3.0, "⅔"),
        (0.75, "¾"),
    )
    for target, glyph in common_fractions:
        if abs(snapped - target) <= 5e-4:
            return glyph
    return f"{snapped:.3f}".rstrip("0").rstrip(".")


def _format_frac_tuple(position: Sequence[float]) -> str:
    return "(" + ", ".join(_format_frac_component(float(v)) for v in position) + ")"


#: The widest Candidate cell a catalogued site's name may make: as wide as a sampled
#: candidate's name, so a long site name is cut short rather than widening the column.
_CATALOGUE_NAME_WIDTH_TEXT = "General · (0.000, 0.000, 0.000)"


def _catalogue_site_row_name(
    candidate: TransitionStateCandidate,
    catalogue: Mapping[str, CatalogueSiteNote],
    metrics: QFontMetrics | None,
) -> str:
    """The Candidate cell of a candidate listed for a catalogued site; ``""`` if unnamed.

    ``'TS 1' · 48j`` at the site's own position, ``Copy of 'TS 1' · 48j`` at a symmetry
    copy of it. With ``metrics``, a long site name is elided to keep the cell no wider
    than a sampled candidate's.
    """

    match = next((m for m in candidate.catalogue_matches if m.key in catalogue), None)
    if match is None:
        return ""
    named = catalogue[match.key].name
    wyckoff = candidate.wyckoff_label.strip()
    prefix = "Copy of " if match.symmetry_copy else ""
    # A site named by its Wyckoff position (``16m · site 2``) is not told it twice.
    suffix = "" if not wyckoff or named.startswith(f"{wyckoff} ") else f" · {wyckoff}"
    if metrics is not None:
        room = metrics.horizontalAdvance(_CATALOGUE_NAME_WIDTH_TEXT) - metrics.horizontalAdvance(
            f"{prefix}''{suffix}"
        )
        if metrics.horizontalAdvance(named) > room:
            named = metrics.elidedText(named, Qt.TextElideMode.ElideRight, max(room, 0)) or "…"
    return f"{prefix}'{named}'{suffix}"


def _candidate_display_name(
    candidate: TransitionStateCandidate,
    catalogue: Mapping[str, CatalogueSiteNote] | None = None,
    metrics: QFontMetrics | None = None,
) -> str:
    wyckoff = candidate.wyckoff_label.strip()
    if candidate.source == "catalogue_site" and catalogue:
        # Listed because a catalogued site is here: named after the site.
        named = _catalogue_site_row_name(candidate, catalogue, metrics)
        if named:
            return named
    sym = (candidate.site_symmetry_symbol or "").strip()
    dim = int(candidate.locus_dimension)
    if dim == 0:
        coords = _format_frac_tuple(candidate.fractional_position)
        return f"{wyckoff} · {coords}" if wyckoff else coords
    if dim == 1:
        axis_label = f"axis ({sym})" if sym and sym != "1" else "1D line"
        return f"{wyckoff} · {axis_label}" if wyckoff else axis_label.capitalize()
    if dim == 2:
        plane_label = f"mirror ({sym})" if sym and sym != "1" else "2D plane"
        return f"{wyckoff} · {plane_label}" if wyckoff else plane_label.capitalize()
    if candidate.source == "idpp_midpoint":
        return "IDPP midpoint"
    if candidate.source == "voronoi_aperture":
        return "Voronoi aperture"
    coords = _format_frac_tuple(candidate.fractional_position)
    if wyckoff:
        return f"{wyckoff} · {coords}"
    # A general position is a claim about the site symmetry; without one, only the place.
    if candidate.verdict is SiteVerdict.SYMMETRY_UNDETERMINED:
        return coords
    return f"General · {coords}"


def _state_display_name(
    state: ExplorerCandidateState,
    catalogue: Mapping[str, CatalogueSiteNote] | None = None,
    metrics: QFontMetrics | None = None,
) -> str:
    """The Candidate cell for the selected position: once moved, named by where it is.

    A moved 3D seed is named by the Wyckoff position it is now on, not by the method that
    found it, which its tooltip keeps (``Started from …``). A catalogued-site candidate
    keeps its site's name until it is moved.
    """

    displayed = state.displayed_candidate
    if displayed.source == "catalogue_site" and not _state_moved(state):
        return _candidate_display_name(displayed, catalogue, metrics)
    if state.position_symmetry is None or int(displayed.locus_dimension) != 3:
        return _candidate_display_name(displayed)
    coords = _format_frac_tuple(displayed.fractional_position)
    label = displayed.wyckoff_label.strip()
    return f"{label} · {coords}" if label else coords


def _candidate_locus_label(candidate: TransitionStateCandidate) -> str:
    dim = int(candidate.locus_dimension)
    sym = (candidate.site_symmetry_symbol or "").strip()
    sym_suffix = f" ({sym})" if sym and sym != "1" else ""
    if dim == 0:
        return f"0D point{sym_suffix}"
    if dim == 1:
        return f"1D line{sym_suffix}"
    if dim == 2:
        return f"2D plane{sym_suffix}"
    return "3D general"


def _method_words(candidate: TransitionStateCandidate) -> list[str]:
    methods = candidate.generating_methods or (candidate.source,)
    return [
        _IDPP_FALLBACK_WORDS
        if method == "idpp_midpoint" and candidate.idpp_linear_fallback
        else _METHOD_WORDS.get(method, "geometric search")
        for method in methods
    ]


def _operation_words(kind: OperationKind, order: int) -> str:
    if kind is OperationKind.INVERSION:
        return "Inversion"
    if kind is OperationKind.MIRROR:
        return "A mirror"
    fold = _ORDER_WORDS.get(order, f"{order}-fold")
    if kind is OperationKind.ROTOINVERSION:
        return f"A {fold} rotoinversion"
    return f"A {fold} rotation"


def _endpoint_element_note(kind: OperationKind, order: int, endpoint: str) -> str:
    if kind is OperationKind.MIRROR:
        return f"This mirror contains the {endpoint} site."
    fold = _ORDER_WORDS.get(order, f"{order}-fold")
    return f"This {fold} axis passes through the {endpoint} site."


def _verdict_of(candidate: TransitionStateCandidate, site: SiteJudgement | None) -> SiteVerdict:
    if site is not None:
        return site.verdict
    return candidate.verdict


def candidate_verdict_text(
    candidate: TransitionStateCandidate, *, site: SiteJudgement | None = None
) -> str:
    """The Symmetry column: the verdict on the candidate, or on ``site`` when given."""

    return VERDICT_TEXT[_verdict_of(candidate, site)]


def candidate_verdict_sentence(
    candidate: TransitionStateCandidate,
    *,
    site: SiteJudgement | None = None,
    below_floor: bool | None = None,
    catalogue: Mapping[str, CatalogueSiteNote] | None = None,
) -> str:
    """What the verdict says, then the notes on the row: the verdict card's text.

    ``site`` judges a position the user moved the candidate to; ``below_floor`` is
    whether the live clearance shown is under the floor (see :func:`clearance_floor_note`).
    ``catalogue`` words the catalogued sites the candidate matches
    (:func:`catalogue_match_note`); give it only for the position discovery found.
    """

    site = site if site is not None else candidate.site
    verdict = _verdict_of(candidate, site)
    lines: list[str] = []
    if verdict is SiteVerdict.NOT_A_DIRECT_SADDLE and site is not None:
        if site.exclusion is Exclusion.ON_INITIAL_SITE:
            lines.append(ON_SITE_SENTENCE.format(endpoint="initial"))
        elif site.exclusion is Exclusion.ON_FINAL_SITE:
            lines.append(ON_SITE_SENTENCE.format(endpoint="final"))
        elif site.exclusion is Exclusion.BEYOND_AN_ENDPOINT:
            lines.append(BEYOND_AN_ENDPOINT_SENTENCE)
        else:
            kind, order = site.moving_operation or (OperationKind.ROTATION, 2)
            lines.append(PAIR_MOVED_SENTENCE.format(operation=_operation_words(kind, order)))
        # The force is reported apart from the verdict.
        if site.free_force_components == 0:
            lines.append(ZERO_FORCE_SENTENCE)
        elif site.along_hop_force_zero:
            lines.append(ZERO_ALONG_HOP_SENTENCE)
    else:
        lines.append(VERDICT_SENTENCE[verdict])
    if site is not None:
        lines.extend(
            _endpoint_element_note(element.kind, element.order, element.endpoint)
            # The initial site's note before the final site's.
            for element in sorted(
                site.endpoint_elements, key=lambda element: element.endpoint != "initial"
            )
        )
        if site.through_both_dimension in (1, 2) and verdict not in (
            SiteVerdict.LINE_THROUGH_BOTH_SITES,
            SiteVerdict.PLANE_THROUGH_BOTH_SITES,
        ):
            kind = "line" if site.through_both_dimension == 1 else "plane"
            lines.append(THROUGH_BOTH_NOTE.format(kind=kind))
    if catalogue:
        match_note = catalogue_match_note(candidate, catalogue)
        if match_note:
            lines.append(match_note)
    note = clearance_floor_note(candidate, below_floor)
    if note:
        lines.append(note)
    return " ".join(lines)


def candidate_verdict_tooltip(
    candidate: TransitionStateCandidate,
    *,
    site: SiteJudgement | None = None,
    below_floor: bool | None = None,
    moved: bool = False,
    catalogue: Mapping[str, CatalogueSiteNote] | None = None,
) -> str:
    """The Symmetry cell's tooltip: the card's text, every method that found the candidate,
    and each catalogued site it matches.

    ``moved``: the user has moved the candidate, so the methods found where it started
    and the catalogue matches, which are of that position, are left out.
    """

    methods = listed(_method_words(candidate))
    found_by = f"Started from {methods}." if moved else f"Found by {methods}."
    catalogue = None if moved else catalogue
    sentence = candidate_verdict_sentence(
        candidate, site=site, below_floor=below_floor, catalogue=catalogue
    )
    details = catalogue_match_details(candidate, catalogue) if catalogue else ""
    return f"{sentence} {found_by}" + (f"\n{details}" if details else "")


def _state_below_floor(state: ExplorerCandidateState) -> bool | None:
    """Whether the live clearance shown for the selected position is under the floor."""

    if not math.isfinite(state.clearance_ang):
        return None
    return state.clearance_ang < TS_CANDIDATE_CLEARANCE_FLOOR_ANG


def _catalogue_only(candidate: TransitionStateCandidate) -> bool:
    """Whether only a catalogued site put ``candidate`` in the list."""

    return set(candidate.generating_methods or (candidate.source,)) == {"catalogue_site"}


def _same_positions(
    old: Sequence[TransitionStateCandidate], new: Sequence[TransitionStateCandidate]
) -> bool:
    """Whether two candidate lists hold the same discovered positions, in any order.

    A candidate only a catalogued site put in the list is left out: it comes and goes
    with the catalogue, not with discovery.
    """

    def discovered(candidates: Sequence[TransitionStateCandidate]) -> list[tuple[float, ...]]:
        return sorted(c.fractional_position for c in candidates if not _catalogue_only(c))

    return discovered(old) == discovered(new)


def _state_moved(state: ExplorerCandidateState) -> bool:
    """Whether the selected position is not where discovery found the candidate."""

    return not np.allclose(
        state.cartesian_position_ang, state.candidate.cartesian_position_ang, atol=1e-6
    )


def _is_weak_main_row(candidate: TransitionStateCandidate) -> bool:
    """A main row that is no reason to keep clear geometric seeds out of sight."""

    return (
        candidate.below_clearance_floor
        or candidate.on_endpoint
        or candidate.verdict is SiteVerdict.NOT_A_DIRECT_SADDLE
    )


def _display_order(
    candidates: Sequence[TransitionStateCandidate],
) -> list[TransitionStateCandidate]:
    """The main list in its ranked order, then the geometric extras under Details.

    When every main row is under the clearance floor, on an endpoint or not a direct
    saddle, and an extra is clear, nothing waits under Details: the ranked order is
    the list, and it puts clear geometric seeds ahead of those rows.
    """

    main = [cand for cand in candidates if not cand.is_geometric_extra]
    extras = [cand for cand in candidates if cand.is_geometric_extra]
    if all(_is_weak_main_row(cand) for cand in main) and not all(
        cand.below_clearance_floor for cand in extras
    ):
        return list(candidates)
    return [*main, *extras]


def _details_start(displayed: Sequence[TransitionStateCandidate]) -> int:
    """The first row under Details: the end of the list when nothing waits there.

    Nothing does when the extras are all there is, or when they rank among the main
    candidates because no main row is a reason to hide them.
    """

    main = sum(1 for cand in displayed if not cand.is_geometric_extra)
    if main and all(cand.is_geometric_extra for cand in displayed[main:]):
        return main
    return len(displayed)


def hop_symmetry_text(
    hop_symmetry: HopSymmetry | None, candidates: Sequence[TransitionStateCandidate]
) -> str:
    """The line above a hop's candidates; empty when there is none."""

    if hop_symmetry is HopSymmetry.CONSTRAINED:
        # Only the verdicts count: a position excluded as a direct saddle is not counted,
        # whatever its force sentence says. Only sampled positions count: a candidate
        # listed for a catalogued site alone was not sampled.
        candidates = [cand for cand in candidates if not _catalogue_only(cand)]
        exchange = sum(1 for cand in candidates if cand.verdict in ZERO_ALONG_HOP_VERDICTS)
        through_both = sum(1 for cand in candidates if cand.verdict in THROUGH_BOTH_VERDICTS)
        sentences = []
        if exchange:
            sentences.append(
                ZERO_ALONG_HOP_COUNT_TEXT.format(
                    count=plural(exchange, "sampled position has", "sampled positions have")
                )
            )
        if through_both:
            sentences.append(
                THROUGH_BOTH_COUNT_TEXT.format(
                    count=plural(through_both, "sampled position lies", "sampled positions lie")
                )
            )
        return " ".join(sentences)
    return HOP_SYMMETRY_TEXT.get(hop_symmetry, "") if hop_symmetry is not None else ""


def _hop_bend_angle_deg(
    point_cartesian: Sequence[float],
    start_cartesian: Sequence[float],
    end_cartesian: Sequence[float],
) -> float | None:
    point = np.asarray(point_cartesian, dtype=float).reshape(3)
    v_start = np.asarray(start_cartesian, dtype=float).reshape(3) - point
    v_end = np.asarray(end_cartesian, dtype=float).reshape(3) - point
    norm_start = float(np.linalg.norm(v_start))
    norm_end = float(np.linalg.norm(v_end))
    if norm_start <= 1e-12 or norm_end <= 1e-12:
        return None
    cos_angle = float(np.clip(np.dot(v_start, v_end) / (norm_start * norm_end), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_angle)))


@dataclass(frozen=True, slots=True)
class _UepProfileRequest:
    generation: int
    structure: Structure
    uep_field: UepField
    start_fractional: tuple[float, float, float]
    end_fractional: tuple[float, float, float]
    clearance_profile: HopProfile
    via_fractional: tuple[float, float, float] | None = None
    s_ts: float | None = None
    ts_clearance_ang: float | None = None
    candidate: TransitionStateCandidate | None = None
    coords_ang: tuple[float, ...] = ()
    anchor_cartesian: tuple[float, float, float] | None = None
    precomputed_uep_ev: float | None = None
    uep_cache_key: tuple[Any, ...] | None = None


@dataclass(frozen=True, slots=True)
class _UepSnapRequest:
    generation: int
    candidate: TransitionStateCandidate
    structure: Structure
    uep_field: UepField
    anchor_cartesian: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class _UepProfileResult:
    clearance_profile: HopProfile
    uep_profile: HopProfile | None
    s_ts: float | None
    ts_clearance_ang: float | None
    ts_uep_ev: float | None
    ts_uep_mev: float | None
    uep_cache_key: tuple[Any, ...] | None = None


class _WorkerMailbox:
    """Plain-Python thread-safe result mailbox holding zero Qt objects."""

    __slots__ = ("_items", "_lock")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[tuple[int, object]] = []

    def put(self, generation: int, payload: object) -> None:
        with self._lock:
            self._items.append((generation, payload))

    def drain(self) -> list[tuple[int, object]]:
        with self._lock:
            items = list(self._items)
            self._items.clear()
            return items


def _uep_profile_worker_entry(request: _UepProfileRequest, mailbox: _WorkerMailbox) -> None:
    """Compute UEP hop profile and active-point potential off the GUI thread."""

    result: _UepProfileResult | None = None
    try:
        abs_profile = hop_uep_profile(
            request.uep_field,
            request.start_fractional,
            request.end_fractional,
            lattice_vectors=request.structure.lattice_vectors,
            via_fractional=request.via_fractional,
            n_points=_PROFILE_SAMPLE_POINTS,
            relative_to_start=False,
            preserve_via_image=True,
        )
        uep_profile: HopProfile | None = None
        ts_uep_ev = request.precomputed_uep_ev
        ts_uep_mev: float | None = None
        if abs_profile.values:
            start_uep_ev = abs_profile.values[0]
            uep_profile = HopProfile(
                reaction_coordinates=abs_profile.reaction_coordinates,
                distances_ang=abs_profile.distances_ang,
                fractional_positions=abs_profile.fractional_positions,
                cartesian_positions_ang=abs_profile.cartesian_positions_ang,
                values=tuple(v - start_uep_ev for v in abs_profile.values),
                unit=abs_profile.unit,
            )
            if (
                ts_uep_ev is None
                and request.candidate is not None
                and request.anchor_cartesian is not None
            ):
                point_eval = evaluate_locus_position(
                    request.candidate.locus,
                    request.coords_ang,
                    request.structure,
                    anchor_cartesian_ang=request.anchor_cartesian,
                    start_fractional=request.start_fractional,
                    end_fractional=request.end_fractional,
                    uep_field=request.uep_field,
                )
                ts_uep_ev = point_eval.uep_potential_ev
            if ts_uep_ev is not None and math.isfinite(ts_uep_ev):
                ts_uep_mev = (ts_uep_ev - start_uep_ev) * MEV_PER_EV
        result = _UepProfileResult(
            clearance_profile=request.clearance_profile,
            uep_profile=uep_profile,
            s_ts=request.s_ts,
            ts_clearance_ang=request.ts_clearance_ang,
            ts_uep_ev=ts_uep_ev,
            ts_uep_mev=ts_uep_mev,
            uep_cache_key=request.uep_cache_key,
        )
    except Exception:  # noqa: BLE001 - guarantee worker completion clears busy state on any failure
        result = None
    finally:
        mailbox.put(request.generation, result)


def _uep_snap_worker_entry(request: _UepSnapRequest, mailbox: _WorkerMailbox) -> None:
    """Run ``snap_locus_to_uep_optimum`` off the GUI thread without holding Qt references."""

    evaluation: LocusEvaluation | None = None
    try:
        evaluation = snap_locus_to_uep_optimum(
            request.candidate.locus,
            request.structure,
            request.uep_field,
            start_fractional=request.candidate.start_fractional,
            end_fractional=request.candidate.end_fractional,
            anchor_cartesian_ang=request.anchor_cartesian,
        )
    except Exception:  # noqa: BLE001 - guarantee worker completion clears busy state on any failure
        evaluation = None
    finally:
        mailbox.put(request.generation, evaluation)


def _clip_line_to_box(
    anchor_cartesian: np.ndarray,
    direction_cartesian: np.ndarray,
    lattice: np.ndarray,
    *,
    cell_origin_fractional: Sequence[float] = (0.0, 0.0, 0.0),
    fallback_half_span_ang: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip a 1D Cartesian line ``anchor + t * direction`` against the shifted unit cell."""

    inv_lattice = np.linalg.inv(lattice)
    origin = np.asarray(cell_origin_fractional, dtype=float).reshape(3)
    f0 = anchor_cartesian @ inv_lattice - origin
    df = direction_cartesian @ inv_lattice

    t_low = -float("inf")
    t_high = float("inf")
    for axis in range(3):
        slope = float(df[axis])
        pos = float(f0[axis])
        if abs(slope) <= 1e-12:
            if pos < -1e-6 or pos > 1.0 + 1e-6:
                return (
                    anchor_cartesian - fallback_half_span_ang * direction_cartesian,
                    anchor_cartesian + fallback_half_span_ang * direction_cartesian,
                )
            continue
        t1 = (0.0 - pos) / slope
        t2 = (1.0 - pos) / slope
        t_low = max(t_low, min(t1, t2))
        t_high = min(t_high, max(t1, t2))

    if not (math.isfinite(t_low) and math.isfinite(t_high)) or t_low >= t_high - 1e-6:
        return (
            anchor_cartesian - fallback_half_span_ang * direction_cartesian,
            anchor_cartesian + fallback_half_span_ang * direction_cartesian,
        )
    return (
        anchor_cartesian + t_low * direction_cartesian,
        anchor_cartesian + t_high * direction_cartesian,
    )


def _plane_cell_origin(unwrapped_fractional: Sequence[float]) -> tuple[float, float, float]:
    coords = [float(value) for value in unwrapped_fractional]
    if all(-1e-6 <= value <= 1.0 + 1e-6 for value in coords):
        return (0.0, 0.0, 0.0)
    return (
        float(math.floor(coords[0])),
        float(math.floor(coords[1])),
        float(math.floor(coords[2])),
    )


def _structure_signature(structure: Structure | None) -> tuple[Any, ...] | None:
    if structure is None:
        return None
    return (
        tuple(tuple(round(float(c), 9) for c in row) for row in structure.lattice_vectors),
        tuple(str(s) for s in structure.species),
        tuple(tuple(round(float(c), 9) for c in row) for row in structure.fractional_positions),
    )


class _ExplorerSplitter(QSplitter):
    """Splitter that yields its minimum height so sibling panels keep their natural height."""

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        return QSize(super().sizeHint().width(), self.minimumSizeHint().height())


class _HopProfilePlot(QWidget):
    """Live clearance d_min(s) and optional UEP potential V_UEP(s) profile along A → TS → B."""

    # Wide enough for both y-axes' labels (clearance left, UEP right) at the
    # Choose transition state window's smallest size.
    _MINIMUM_CANVAS_SIZE = (280, 120)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._clearance_profile: HopProfile | None = None
        self._uep_profile: HopProfile | None = None
        self._ts_reaction_coord: float | None = None
        self._ts_clearance_ang: float | None = None
        self._ts_uep_mev: float | None = None
        self._drawn_palette = current_palette()
        self._axes: Axes | None = None
        self._uep_axes: Axes | None = None

        self._figure, self._canvas = create_plot_canvas(
            figsize=(4.4, 2.0),
            facecolor=self._drawn_palette.bg_primary,
            minimum_size=self._MINIMUM_CANVAS_SIZE,
        )
        self._canvas.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._canvas.setAccessibleName("Hop clearance and UEP profile")
        self._frame = PlotFrame(self._canvas, title="Hop clearance and UEP profile", parent=self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._frame)
        self._redraw()

    @property
    def frame(self) -> PlotFrame:
        return self._frame

    @property
    def figure(self):
        return self._figure

    @property
    def canvas(self):
        return self._canvas

    @property
    def primary_axes(self) -> Axes | None:
        return self._axes

    @property
    def uep_axes(self) -> Axes | None:
        return self._uep_axes

    def clear_profile(self) -> None:
        self._clearance_profile = None
        self._uep_profile = None
        self._ts_reaction_coord = None
        self._ts_clearance_ang = None
        self._ts_uep_mev = None
        self._redraw()

    def set_profiles(
        self,
        clearance_profile: HopProfile | None,
        *,
        uep_profile: HopProfile | None = None,
        ts_reaction_coord: float | None = None,
        ts_clearance_ang: float | None = None,
        ts_uep_mev: float | None = None,
    ) -> None:
        self._clearance_profile = clearance_profile
        self._uep_profile = uep_profile
        self._ts_reaction_coord = ts_reaction_coord
        self._ts_clearance_ang = ts_clearance_ang
        self._ts_uep_mev = ts_uep_mev
        self._redraw()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if (
            is_theme_change_event(event)
            and hasattr(self, "_drawn_palette")
            and current_palette() != self._drawn_palette
        ):
            self._redraw()

    def _redraw(self) -> None:
        palette = current_palette()
        series = plot_series_colours()
        overlays = structure_overlay_colours(palette)
        self._drawn_palette = palette
        self._figure.set_facecolor(palette.bg_primary)
        self._figure.clear()
        self._axes = None
        self._uep_axes = None

        axes = self._figure.add_subplot()
        self._axes = axes
        style_plot_axes(axes, facecolor=palette.bg_primary)

        if self._clearance_profile is None or not self._clearance_profile.reaction_coordinates:
            axes.set_xticks([])
            axes.set_yticks([])
            axes.text(
                0.5,
                0.5,
                "Select a hop and candidate locus to view clearance and UEP profiles.",
                transform=axes.transAxes,
                ha="center",
                va="center",
                color=palette.text_muted,
                wrap=True,
            )
            self._canvas.draw_idle()
            return

        has_uep = bool(self._uep_profile is not None and self._uep_profile.reaction_coordinates)
        axes.set_title(
            "Hop clearance and UEP profile" if has_uep else "Hop clearance profile",
            loc="left",
            fontsize=plot_text_sizes().body,
            color=palette.text_primary,
            pad=15.0,
        )
        s_vals = np.asarray(self._clearance_profile.reaction_coordinates, dtype=float)
        clearance_vals = np.asarray(self._clearance_profile.values, dtype=float)
        handles = []
        labels = []
        (clearance_line,) = axes.plot(
            s_vals,
            clearance_vals,
            color=series.energy,
            linewidth=1.8,
            label="Host clearance (Å)",
        )
        handles.append(clearance_line)
        labels.append("Clearance (Å)")
        axes.set_xlabel("Reaction coordinate s")
        axes.set_ylabel("Clearance (Å)", color=series.energy, fontsize=plot_text_sizes().caption)
        axes.tick_params(axis="y", colors=series.energy)
        axes.set_xlim(0.0, 1.0)

        if self._ts_reaction_coord is not None and math.isfinite(self._ts_reaction_coord):
            axes.axvline(
                self._ts_reaction_coord,
                color=overlays.transition_state_marker,
                linestyle="--",
                linewidth=1.2,
                alpha=0.85,
            )
            if self._ts_clearance_ang is not None and math.isfinite(self._ts_clearance_ang):
                axes.plot(
                    [self._ts_reaction_coord],
                    [self._ts_clearance_ang],
                    linestyle="none",
                    marker="D",
                    markersize=7.0,
                    markerfacecolor=overlays.transition_state_marker,
                    markeredgecolor=palette.bg_primary,
                    zorder=5,
                )

        if self._uep_profile is not None and self._uep_profile.reaction_coordinates:
            uep_s = np.asarray(self._uep_profile.reaction_coordinates, dtype=float)
            uep_mev = np.asarray(self._uep_profile.values, dtype=float) * MEV_PER_EV
            uep_axes = axes.twinx()
            self._uep_axes = uep_axes
            uep_axes.set_facecolor("none")
            uep_axes.grid(False)
            for spine_name, spine in uep_axes.spines.items():
                spine.set_visible(spine_name == "right")
                spine.set_color(palette.border)
            (uep_line,) = uep_axes.plot(
                uep_s,
                uep_mev,
                color=series.stress,
                linewidth=1.6,
                linestyle="-",
                label=_UEP_LEGEND_LABEL,
            )
            handles.append(uep_line)
            labels.append(_UEP_LEGEND_LABEL)
            uep_axes.set_ylabel(
                "ΔUEP (meV)", color=series.stress, fontsize=plot_text_sizes().caption
            )
            uep_axes.tick_params(axis="y", colors=series.stress)
            if (
                self._ts_reaction_coord is not None
                and self._ts_uep_mev is not None
                and math.isfinite(self._ts_reaction_coord)
                and math.isfinite(self._ts_uep_mev)
            ):
                uep_axes.plot(
                    [self._ts_reaction_coord],
                    [self._ts_uep_mev],
                    linestyle="none",
                    marker="D",
                    markersize=6.5,
                    markerfacecolor=series.stress,
                    markeredgecolor=palette.bg_primary,
                    zorder=5,
                )

        if len(handles) > 1:
            legend = axes.legend(handles, labels, loc="upper left")
            style_plot_legend(legend, frame_alpha=0.88)

        self._canvas.draw_idle()


#: The longest text the verdict card shows: its height is fixed for it, so the layout
#: never moves when the selection changes.
#: Lines of sentence the verdict card always keeps room for: most verdicts need one or two,
#: so moving between ordinary rows never changes its height. A longer text grows the card
#: rather than being cut.
_CARD_SENTENCE_LINES = 3


class _VerdictCard(QFrame):
    """The selected candidate's verdict: a bold title, what it says, and its live metrics.

    A bar down the left edge carries its tone: the palette's ``success`` colour for a
    symmetry constraint, muted for a geometric seed, warning for a caution.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        style_verdict_card(self, "muted")
        self.setAccessibleName("Selected candidate's symmetry")
        layout = QVBoxLayout(self)
        # A card's side margins, half its top and bottom: the card sits under the table
        # and every pixel it keeps is a table row the chooser loses.
        margins = card_margins()
        layout.setContentsMargins(margins.left(), SPACING.xs, margins.right(), SPACING.xs)
        layout.setSpacing(SPACING.xs)
        self.title_label = QLabel("", self)
        self.title_label.setAccessibleName("Symmetry verdict")
        title_font = QFont(self.title_label.font())
        title_font.setBold(True)
        self.title_label.setFont(title_font)
        self.sentence_label = QLabel("", self)
        self.sentence_label.setWordWrap(True)
        self.sentence_label.setAccessibleName("What the verdict says")
        self.sentence_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.sentence_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.metrics_label = ElidingLabel("", self)
        self.metrics_label.setAccessibleName("Selected candidate's clearance, path bend and UEP")
        style_hint_text(self.metrics_label)
        # The live metrics share the title's row, leaving the sentence the card's height.
        self.metrics_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(form_spacing())
        title_row.addWidget(self.title_label)
        title_row.addWidget(self.metrics_label, 1)
        layout.addLayout(title_row)
        layout.addWidget(self.sentence_label)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._sentence = ""
        self._note: tuple[str, str] | None = None

    def set_verdict(
        self,
        title: str,
        sentence: str,
        tone: str,
        *,
        note: tuple[str, str] | None = None,
        tooltip: str = "",
    ) -> None:
        """Show the verdict; ``note`` is a template with ``{name}`` and the name in it.

        The note follows the sentence, its name elided as far as the card's reserved
        lines need, and left out when even that does not fit. ``tooltip`` (else the
        sentence) carries everything the card leaves out.
        """

        self.title_label.setText(title)
        self._sentence = sentence
        self._note = note
        self.sentence_label.setText(self._composed(note[1] if note else ""))
        self.sentence_label.setToolTip(tooltip or self.sentence_label.text())
        style_verdict_card(self, tone)
        self._fix_sentence_height()

    def _composed(self, name: str) -> str:
        if self._note is None:
            return self._sentence
        note = self._note[0].format(name=name)
        return f"{self._sentence} {note}" if self._sentence else note

    def clear(self) -> None:
        self.set_verdict("", "", "muted")
        self.metrics_label.setText("")

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        self._fix_sentence_height()

    def _fix_sentence_height(self) -> None:
        width = self.sentence_label.width()
        if width <= 0:
            return
        metrics = self.sentence_label.fontMetrics()
        reserved = metrics.lineSpacing() * (_CARD_SENTENCE_LINES - 1) + metrics.height()

        def bounds(text: str) -> QRect:
            return metrics.boundingRect(
                QRect(0, 0, width, 10_000), int(Qt.TextFlag.TextWordWrap), text
            )

        def fits(text: str) -> bool:
            # A word longer than the line overruns the width without adding a line.
            rect = bounds(text)
            return rect.height() <= reserved and rect.width() <= width

        text = self._fitted_text(metrics, fits)
        if self.sentence_label.text() != text:
            self.sentence_label.setText(text)
        needed = max(reserved, bounds(text).height())
        if self.sentence_label.height() != needed:
            self.sentence_label.setFixedHeight(needed)

    def _fitted_text(self, metrics: QFontMetrics, fits: Callable[[str], bool]) -> str:
        """The sentence and as much of the note as the reserved lines hold.

        The site's name is elided by measured width, longest first that fits; a note
        that does not fit even with its name cut to an ellipsis is left out.
        """

        if self._note is None:
            return self._sentence
        name = self._note[1]
        full = self._composed(name)
        if fits(full):
            return full
        if name:
            best = ""
            low, high = 1, metrics.horizontalAdvance(name)
            while low <= high:
                middle = (low + high) // 2
                elided = metrics.elidedText(name, Qt.TextElideMode.ElideRight, middle)
                text = self._composed(elided) if elided else ""
                if text and fits(text):
                    best, low = text, middle + 1
                else:
                    high = middle - 1
            if best:
                return best
        return self._sentence


class TransitionStateExplorerWidget(QWidget):
    """Interactive 3D symmetry-element explorer and Saved transition states handoff panel.

    The widget never mutates project or service records directly; every user
    command is surfaced as a clean Qt signal carrying immutable payloads or IDs.
    """

    hop_changed = Signal(str)
    candidate_state_changed = Signal(object)
    save_transition_state_requested = Signal(object)
    stage_relaxation_requested = Signal(str)
    run_muon_hessian_requested = Signal(str)
    open_modes_requested = Signal(str)
    mark_as_stopping_site_requested = Signal(str)
    nudge_off_ridge_requested = Signal(str)
    open_site_catalogue_requested = Signal()
    remove_transition_state_requested = Signal(str)
    #: Reclassify a catalogued stopping site as a transition state: the hop's key, the site's key.
    reclassify_site_requested = Signal(str, str)
    #: Whether a transition state is offered for a hop changed (``unavailable_reason_for``).
    hop_availability_changed = Signal(str)
    #: Discovery of the hop's loci failed and the user asked to try again.
    retry_discovery_requested = Signal(str)
    #: The selected saved transition state changed.
    saved_selection_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Transition state explorer")

        self._default_structure: Structure | None = None
        self._default_uep_field: UepField | None = None
        self._structure: Structure | None = None
        self._viewer_structure_sig: tuple[Any, ...] | None = None
        self._uep_field: UepField | None = None
        self._hops: list[ExplorerHopOption] = []
        self._candidates: list[TransitionStateCandidate] = []
        #: Rows from here on are geometric extras, under the collapsed ``Details`` toggle.
        self._details_start: int = 0
        self._hop_symmetry: HopSymmetry | None = None
        self._saved_rows: list[SavedTransitionStateRow] = []

        self._active_hop_key: str = ""
        self._discovering_hop_key: str = ""
        #: The hop whose loci discovery failed, and why.
        self._failed_hop_key: str = ""
        self._failed_reason: str = ""
        #: The hop no transition state is offered for, and why (a plain state, not a failure).
        self._unavailable_hop_key: str = ""
        self._unavailable_reason: str = ""
        #: The catalogued sites the active hop's candidates match, by key.
        self._catalogue_sites: Mapping[str, CatalogueSiteNote] = {}
        self._raw_start_frac: tuple[float, float, float] | None = None
        self._raw_end_frac: tuple[float, float, float] | None = None
        self._active_start_frac: np.ndarray | None = None
        self._active_end_frac: np.ndarray | None = None
        self._active_candidate_index: int = -1
        self._active_anchor_cart: np.ndarray | None = None
        self._active_coords_ang: tuple[float, ...] = ()
        self._active_state: ExplorerCandidateState | None = None
        self._slider_bounds: list[tuple[float, float]] = [(-1.5, 1.5), (-1.5, 1.5)]
        self._cached_symmetry_lines: list[dict[str, Any]] = []
        self._locus_ui_mode: int | None = None
        self._tab_order_dirty = True
        self._drawn_palette = current_palette()
        self._closed = False
        self._refreshing_controls = False
        self._frac_edit_session: tuple[int, tuple[float, float, float]] | None = None
        self._last_frac_preview_input: tuple[float, float, float] | None = None
        self._uep_value_cache: dict[tuple[Any, ...], float] = {}

        self._uep_profile_generation = 0
        self._uep_profile_in_flight = False
        self._uep_profile_pending: _UepProfileRequest | None = None
        self._uep_profile_mailbox = _WorkerMailbox()
        self._uep_debounce_timer = QTimer(self)
        self._uep_debounce_timer.setSingleShot(True)
        self._uep_debounce_timer.setInterval(_UEP_PROFILE_DEBOUNCE_MS)
        self._uep_debounce_timer.timeout.connect(self._dispatch_pending_uep_profile)
        # While a slider or edit is dragged, the moved position's verdict is judged at
        # every step but its Wyckoff label, a host-symmetry search, once it settles.
        self._label_debounce_timer = QTimer(self)
        self._label_debounce_timer.setSingleShot(True)
        self._label_debounce_timer.setInterval(_LABEL_DEBOUNCE_MS)
        self._label_debounce_timer.timeout.connect(self._apply_pending_label)

        self._uep_snap_generation = 0
        self._uep_snap_busy = False
        self._uep_snap_in_flight = False
        self._uep_snap_pending: _UepSnapRequest | None = None
        self._uep_snap_mailbox = _WorkerMailbox()

        self._worker_poll_timer = QTimer(self)
        self._worker_poll_timer.setInterval(_WORKER_POLL_INTERVAL_MS)
        self._worker_poll_timer.timeout.connect(self._poll_worker_mailboxes)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, SPACING.xs, 0, 0)
        root.setSpacing(SPACING.xs)

        root.addWidget(self._build_explorer_group(), 1)
        root.addWidget(self._build_saved_group(), 0)

        self._delete_shortcut, self._backspace_shortcut = bind_delete_shortcuts(
            self._saved_table,
            self._on_remove_selected_transition_state,
            action="removing the selected transition state",
        )

        self._sync_locus_controls_for_mode(None)
        self._update_saved_action_states()
        self._refresh_empty_states()

    # ------------------------------------------------------------------
    # Layout builders
    # ------------------------------------------------------------------

    def _build_explorer_group(self) -> QGroupBox:
        self._explorer_group = QGroupBox("Symmetry and saddle explorer", self)
        layout = QVBoxLayout(self._explorer_group)
        layout.setContentsMargins(card_margins())
        layout.setSpacing(SPACING.xs)

        # The model every verdict rests on, and where the verdicts are explained.
        model_row = QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.setSpacing(form_spacing())
        self._model_label = QLabel(MODEL_TEXT, self._explorer_group)
        self._model_label.setWordWrap(True)
        self._model_label.setAccessibleName("Symmetry model")
        style_hint_text(self._model_label)
        # Styled as the hop card's links; a button keeps the Tab walk whole.
        self._judged_link = QPushButton(CANDIDATES_JUDGED_TEXT, self._explorer_group)
        style_link_button(self._judged_link)
        # A link, not the dialog's default: Enter in the table or an edit must not open it.
        self._judged_link.setAutoDefault(False)
        self._judged_link.setDefault(False)
        self._judged_link.setAccessibleName(CANDIDATES_JUDGED_TEXT)
        self._judged_link.setToolTip(
            "Open the user guide's description of how candidates are judged."
        )
        self._judged_link.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(CANDIDATES_JUDGED_URL))
        )
        model_row.addWidget(self._model_label, 1)
        layout.addLayout(model_row)

        # Hop selector row
        hop_row = QHBoxLayout()
        hop_row.setContentsMargins(0, 0, 0, 0)
        hop_row.setSpacing(form_spacing())

        hop_label = QLabel("Hop", self._explorer_group)
        self._hop_combo = ElidingComboBox(self._explorer_group)
        self._hop_combo.setAccessibleName("Hop")
        self._hop_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._hop_combo.setMinimumContentsLength(_HOP_COMBO_MIN_CHARACTERS)
        self._hop_combo.setToolTip(
            "Select a symmetry-distinct muon hop to explore its transition-state loci."
        )
        self._hop_combo.currentIndexChanged.connect(self._on_hop_combo_changed)
        hop_label.setBuddy(self._hop_combo)

        self._hop_summary_label = ElidingLabel("", self._explorer_group)
        style_hint_text(self._hop_summary_label)

        hop_row.addWidget(hop_label)
        hop_row.addWidget(self._hop_combo, 1)
        hop_row.addWidget(self._hop_summary_label, 1)
        # On the hop row rather than beside the model line, so the model line stays one
        # line of hint text and the table keeps the height.
        hop_row.addWidget(self._judged_link)
        layout.addLayout(hop_row)

        # Main horizontal splitter: Candidate Loci table (left) | 3D viewer + PlotFrame (right)
        self._main_splitter = _ExplorerSplitter(Qt.Orientation.Horizontal, self._explorer_group)
        self._main_splitter.setChildrenCollapsible(False)

        self._candidates_pane = QWidget(self._main_splitter)
        left_layout = QVBoxLayout(self._candidates_pane)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(SPACING.xs)

        self._candidates_heading = QLabel("Candidate loci", self._candidates_pane)
        style_hint_text(self._candidates_heading)
        # The seeds toggle shares the heading's row, so the table keeps the height.
        heading_row = QHBoxLayout()
        heading_row.setContentsMargins(0, 0, 0, 0)
        heading_row.setSpacing(form_spacing())
        heading_row.addWidget(self._candidates_heading, 1)
        left_layout.addLayout(heading_row)

        self._hop_symmetry_label = QLabel("", self._candidates_pane)
        self._hop_symmetry_label.setWordWrap(True)
        self._hop_symmetry_label.setAccessibleName("Hop symmetry")
        self._hop_symmetry_label.setVisible(False)
        left_layout.addWidget(self._hop_symmetry_label)

        self._candidates_table = create_workflow_table(
            _CANDIDATE_HEADERS,
            selection_mode=QAbstractItemView.SelectionMode.SingleSelection,
            resize_to_contents_columns=(0, _DISTANCE_COLUMN, _CLEARANCE_COLUMN, _BEND_COLUMN),
            stretch_last_section=False,
            accessible_name="Candidate loci",
            parent=self._candidates_pane,
        )
        set_header_tooltips(self._candidates_table, _CANDIDATE_HEADER_TOOLTIPS)
        # The other columns fit their contents; Symmetry takes the rest. Its verdicts are
        # short, and the card under the table and the cell's tooltip say what each means.
        self._candidates_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Interactive
        )
        # A narrow floor keeps the table unscrolled in a small window, where the verdicts
        # elide; at the chooser's usual sizes the spare width keeps them whole.
        self._candidates_table.setColumnWidth(
            1, self._candidates_table.fontMetrics().horizontalAdvance(_SYMMETRY_COLUMN_FLOOR_TEXT)
        )
        distribute_spare_column_width(self._candidates_table, {1: 1})
        # A cut-short label keeps its start, which says which kind of evidence it is.
        self._candidates_table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._candidates_table.setToolTip(
            "Select a candidate symmetry locus or geometric midpoint to inspect it in 3D."
        )
        self._candidates_table.itemSelectionChanged.connect(self._on_candidate_selection_changed)
        left_layout.addWidget(self._candidates_table, 1)

        self._details_toggle = QToolButton(self._candidates_pane)
        self._details_toggle.setObjectName("sectionToggleButton")
        self._details_toggle.setCheckable(True)
        self._details_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._details_toggle.setIcon(disclosure_icon(False))
        self._details_toggle.setAccessibleName("Show geometric seeds")
        self._details_toggle.setToolTip(
            "Show the Voronoi and Wyckoff seeds whose site symmetry is the identity alone "
            "or could not be established."
        )
        self._details_toggle.toggled.connect(self._on_details_toggled)
        self._details_toggle.setVisible(False)
        heading_row.addWidget(self._details_toggle)

        self._verdict_card = _VerdictCard(self._candidates_pane)
        self._metrics_label = self._verdict_card.metrics_label
        left_layout.addWidget(self._verdict_card)

        self._candidates_empty_label = make_empty_state_label(
            _EMPTY_HOPS_MESSAGE, parent=self._candidates_pane
        )
        left_layout.addWidget(self._candidates_empty_label, 1)
        self._retry_discovery_button = QPushButton("Retry", self._candidates_pane)
        self._retry_discovery_button.setAccessibleName("Retry discovering symmetry loci")
        self._retry_discovery_button.setToolTip("Discover this hop's symmetry loci again.")
        self._retry_discovery_button.clicked.connect(self._on_retry_discovery_clicked)
        self._retry_discovery_button.setVisible(False)
        left_layout.addWidget(self._retry_discovery_button, 0, Qt.AlignmentFlag.AlignHCenter)
        # The locus controls sit under the card, in this column only, so the viewer
        # column runs the explorer's full height and never moves with them. They are
        # built after Retry, which stays the dialog's (hidden) default: Enter in the
        # table or an edit must not save a transition state.
        left_layout.addWidget(self._build_locus_controls_bar(self._candidates_pane))

        self._right_splitter = _ExplorerSplitter(Qt.Orientation.Vertical, self._main_splitter)
        self._right_splitter.setChildrenCollapsible(False)

        self._viewer = AtomicStructureViewer(self._right_splitter)
        self._viewer.setAccessibleName("3D hop and symmetry viewer")
        self._viewer.set_empty_message("Select a hop to inspect its 3D corridor and symmetry loci.")
        self._profile_plot = _HopProfilePlot(self._right_splitter)

        self._right_splitter.addWidget(self._viewer)
        self._right_splitter.addWidget(self._profile_plot)
        # The viewer takes every pixel the window gives the column; the profile keeps
        # its height unless the divider is dragged.
        self._right_splitter.setStretchFactor(0, 1)
        self._right_splitter.setStretchFactor(1, 0)
        self._right_splitter.setSizes([240, 155])

        self._main_splitter.addWidget(self._candidates_pane)
        self._main_splitter.addWidget(self._right_splitter)
        self._main_splitter.setStretchFactor(0, 1)
        self._main_splitter.setStretchFactor(1, 1)
        # The candidate column starts at its minimum (its table and locus rows whole)
        # and the viewer takes the rest; both share any width the window gains.
        self._main_splitter.setSizes([480, 600])
        self._sync_candidates_pane_minimum_width()
        layout.addWidget(self._main_splitter, 1)
        return self._explorer_group

    def _build_locus_controls_bar(self, parent: QWidget) -> QWidget:
        """Two rows: the sliders (or the fixed point) and Save; the fractional
        coordinates and the snaps. Each row keeps one height whichever controls the
        candidate's locus shows, so moving between rows moves nothing."""

        container = QWidget(parent)
        style_inline_group(container)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(SPACING.xs)

        self._locus_inputs_row = QWidget(container)
        style_inline_group(self._locus_inputs_row)
        inputs_layout = QHBoxLayout(self._locus_inputs_row)
        inputs_layout.setContentsMargins(0, 0, 0, 0)
        inputs_layout.setSpacing(SPACING.sm)

        self._fixed_readout_label = QLabel("", self._locus_inputs_row)
        self._fixed_readout_label.setAccessibleName("Fixed locus coordinates")
        self._fixed_readout_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        inputs_layout.addWidget(self._fixed_readout_label)

        # 1D / 2D slider u
        self._u_group = QWidget(self._locus_inputs_row)
        style_inline_group(self._u_group)
        u_layout = QHBoxLayout(self._u_group)
        u_layout.setContentsMargins(0, 0, 0, 0)
        u_layout.setSpacing(SPACING.xs)
        self._u_label = QLabel("u (Å)", self._u_group)
        self._u_slider = QSlider(Qt.Orientation.Horizontal, self._u_group)
        style_slider(self._u_slider)
        self._u_slider.setAccessibleName("Locus position u")
        self._u_slider.setToolTip("Slide along the first symmetry-locus tangent direction in Å.")
        self._u_slider.setRange(-_SLIDER_RESOLUTION, _SLIDER_RESOLUTION)
        self._u_slider.setMinimumWidth(110)
        self._u_slider.valueChanged.connect(self._on_slider_changed)
        self._u_edit = DecimalLineEdit(
            self._u_group,
            minimum=-50.0,
            maximum=50.0,
            decimals=4,
            standard_notation=True,
        )
        self._u_edit.setAccessibleName("Locus offset u in Å")
        self._u_edit.setToolTip("Offset along the first symmetry-locus tangent direction in Å.")
        self._u_edit.set_width_for_values("-0.000", "-10.0000")
        self._u_edit.valueChanged.connect(self._on_locus_offset_edit_changed)
        self._u_edit.editingFinished.connect(self._on_locus_offset_editing_finished)
        self._u_label.setBuddy(self._u_slider)
        u_layout.addWidget(self._u_label)
        u_layout.addWidget(self._u_slider, 1)
        u_layout.addWidget(self._u_edit)
        inputs_layout.addWidget(self._u_group)

        # 2D slider v
        self._v_group = QWidget(self._locus_inputs_row)
        style_inline_group(self._v_group)
        v_layout = QHBoxLayout(self._v_group)
        v_layout.setContentsMargins(0, 0, 0, 0)
        v_layout.setSpacing(SPACING.xs)
        self._v_label = QLabel("v (Å)", self._v_group)
        self._v_slider = QSlider(Qt.Orientation.Horizontal, self._v_group)
        style_slider(self._v_slider)
        self._v_slider.setAccessibleName("Locus position v")
        self._v_slider.setToolTip("Slide along the second symmetry-locus tangent direction in Å.")
        self._v_slider.setRange(-_SLIDER_RESOLUTION, _SLIDER_RESOLUTION)
        self._v_slider.setMinimumWidth(110)
        self._v_slider.valueChanged.connect(self._on_slider_changed)
        self._v_edit = DecimalLineEdit(
            self._v_group,
            minimum=-50.0,
            maximum=50.0,
            decimals=4,
            standard_notation=True,
        )
        self._v_edit.setAccessibleName("Locus offset v in Å")
        self._v_edit.setToolTip("Offset along the second symmetry-locus tangent direction in Å.")
        self._v_edit.set_width_for_values("-0.000", "-10.0000")
        self._v_edit.valueChanged.connect(self._on_locus_offset_edit_changed)
        self._v_edit.editingFinished.connect(self._on_locus_offset_editing_finished)
        self._v_label.setBuddy(self._v_slider)
        v_layout.addWidget(self._v_label)
        v_layout.addWidget(self._v_slider, 1)
        v_layout.addWidget(self._v_edit)
        inputs_layout.addWidget(self._v_group)

        inputs_layout.addStretch(1)

        self._coordinates_row = QWidget(container)
        style_inline_group(self._coordinates_row)
        coordinates_layout = QHBoxLayout(self._coordinates_row)
        coordinates_layout.setContentsMargins(0, 0, 0, 0)
        coordinates_layout.setSpacing(SPACING.sm)

        # Fractional coordinate edits (x, y, z) for 1D / 2D / 3D
        self._frac_group = QWidget(self._coordinates_row)
        style_inline_group(self._frac_group)
        frac_layout = QHBoxLayout(self._frac_group)
        frac_layout.setContentsMargins(0, 0, 0, 0)
        frac_layout.setSpacing(SPACING.xs)
        frac_label = QLabel("Fractional", self._frac_group)
        frac_layout.addWidget(frac_label)

        self._frac_edits: list[DecimalLineEdit] = []
        for axis_index, axis in enumerate(("x", "y", "z")):
            edit = DecimalLineEdit(
                self._frac_group,
                minimum=-10.0,
                maximum=10.0,
                decimals=5,
                standard_notation=True,
                caption=axis,
            )
            edit.setAccessibleName(f"Fractional coordinate {axis}")
            edit.setToolTip(
                f"Fractional coordinate {axis} of the active transition-state position."
            )
            edit.set_width_for_values("0.0000", "-1.00000")
            edit.valueChanged.connect(
                lambda value, idx=axis_index: self._on_fractional_edit_changed(idx, value)
            )
            edit.editingFinished.connect(
                lambda idx=axis_index: self._on_fractional_editing_finished(idx)
            )
            frac_layout.addWidget(edit)
            self._frac_edits.append(edit)
        coordinates_layout.addWidget(self._frac_group)
        coordinates_layout.addStretch(1)

        self._snap_clearance_button = QPushButton("Snap to max clearance", self._coordinates_row)
        self._snap_clearance_button.setAccessibleName("Snap to max clearance")
        self._snap_clearance_button.clicked.connect(self._on_snap_max_clearance)

        self._snap_uep_button = QPushButton("Snap to UEP", self._coordinates_row)
        self._snap_uep_button.setAccessibleName("Snap to UEP")
        self._snap_uep_button.clicked.connect(self._on_snap_uep)

        self._save_ts_button = QPushButton("Save transition state", self._locus_inputs_row)
        self._save_ts_button.setAccessibleName("Save transition state")
        self._save_ts_button.clicked.connect(self._on_save_transition_state)

        inputs_layout.addWidget(self._save_ts_button)
        coordinates_layout.addWidget(self._snap_clearance_button)
        coordinates_layout.addWidget(self._snap_uep_button)
        outer.addWidget(self._locus_inputs_row)
        outer.addWidget(self._coordinates_row)
        return container

    def _build_saved_group(self) -> QGroupBox:
        self._saved_group = QGroupBox("Saved transition states", self)
        layout = QVBoxLayout(self._saved_group)
        layout.setContentsMargins(card_margins())
        layout.setSpacing(SPACING.xs)

        self._saved_table = create_workflow_table(
            _SAVED_HEADERS,
            selection_mode=QAbstractItemView.SelectionMode.SingleSelection,
            resize_to_contents_columns=(3, 4, 6),
            stretch_last_section=False,
            accessible_name="Saved transition states",
            prefer_maximum_height=True,
            parent=self._saved_group,
        )
        set_header_tooltips(self._saved_table, _SAVED_HEADER_TOOLTIPS)
        distribute_spare_column_width(self._saved_table, {0: 2, 1: 2, 2: 2, 5: 2})
        self._saved_table.setToolTip(
            "Select a saved transition state to relax, check its Hessian, reclassify, or remove it."
        )
        self._saved_table.itemSelectionChanged.connect(self._update_saved_action_states)
        self._saved_table.itemSelectionChanged.connect(self.saved_selection_changed.emit)
        layout.addWidget(self._saved_table)

        self._saved_empty_label = QLabel(_EMPTY_SAVED_MESSAGE, self._saved_group)
        self._saved_empty_label.setWordWrap(True)
        style_hint_text(self._saved_empty_label)
        layout.addWidget(self._saved_empty_label)

        buttons_bar = QWidget(self._saved_group)
        style_inline_group(buttons_bar)
        buttons_layout = WrappingRowLayout(buttons_bar, spacing=SPACING.sm)
        buttons_layout.setContentsMargins(0, 0, 0, 0)

        self._stage_relaxation_button = QPushButton("Stage relaxation", buttons_bar)
        self._stage_relaxation_button.setAccessibleName("Stage relaxation")
        self._stage_relaxation_button.clicked.connect(self._emit_stage_relaxation)

        self._hessian_button = QPushButton("Run muon Hessian…", buttons_bar)
        self._hessian_button.setAccessibleName("Run muon Hessian")
        self._hessian_button.clicked.connect(self._emit_run_hessian)

        self._open_modes_button = QPushButton("Open modes", buttons_bar)
        self._open_modes_button.setAccessibleName("Open modes")
        self._open_modes_button.clicked.connect(self._emit_open_modes)

        self._mark_stopping_site_button = QPushButton("Mark as stopping site", buttons_bar)
        self._mark_stopping_site_button.setAccessibleName("Mark as stopping site")
        self._mark_stopping_site_button.clicked.connect(self._emit_mark_as_stopping_site)

        self._nudge_off_ridge_button = QPushButton("Nudge off ridge…", buttons_bar)
        self._nudge_off_ridge_button.setAccessibleName("Nudge off ridge")
        self._nudge_off_ridge_button.clicked.connect(self._emit_nudge_off_ridge)

        self._open_site_catalogue_button = QPushButton("Site catalogue…", buttons_bar)
        self._open_site_catalogue_button.setAccessibleName("Site catalogue")
        self._open_site_catalogue_button.setToolTip(
            "Open the Site catalogue to browse, rename, or reclassify stopping sites and "
            "transition states."
        )
        self._open_site_catalogue_button.clicked.connect(self.open_site_catalogue_requested)

        self._remove_ts_button = QPushButton("Remove", buttons_bar)
        self._remove_ts_button.setAccessibleName("Remove transition state")
        self._remove_ts_button.clicked.connect(self._on_remove_selected_transition_state)

        # Acts on the candidate selected above, not on this table's selection.
        self._reclassify_site_button = QPushButton(RECLASSIFY_SITE_TEXT, buttons_bar)
        self._reclassify_site_button.setAccessibleName("Reclassify site as transition state")
        self._reclassify_site_button.clicked.connect(self._emit_reclassify_site)

        for button in (
            self._stage_relaxation_button,
            self._hessian_button,
            self._open_modes_button,
            self._mark_stopping_site_button,
            self._nudge_off_ridge_button,
            self._open_site_catalogue_button,
            self._remove_ts_button,
            self._reclassify_site_button,
        ):
            buttons_layout.addWidget(button)
        layout.addWidget(buttons_bar)

        fit_table_height_to_rows(
            self._saved_table,
            minimum_rows=_MIN_SAVED_ROWS,
            maximum_rows=_MAX_SAVED_ROWS,
        )
        return self._saved_group

    # ------------------------------------------------------------------
    # Public view-model API
    # ------------------------------------------------------------------

    @property
    def viewer(self) -> AtomicStructureViewer:
        """The embedded 3D structure and symmetry-element viewer."""

        return self._viewer

    @property
    def profile_plot(self) -> _HopProfilePlot:
        """The embedded live clearance and UEP profile plot."""

        return self._profile_plot

    def selected_hop_key(self) -> str:
        """Return the currently selected hop key, or ``""`` when none is selected."""

        data = self._hop_combo.currentData()
        return str(data) if isinstance(data, str) else ""

    def active_candidate_state(self) -> ExplorerCandidateState | None:
        """Return the current evaluated candidate position, or ``None``."""

        return self._active_state

    def selected_saved_site_id(self) -> str:
        """Return the selected saved transition-state ID, or ``""``."""

        row = self._selected_saved_row()
        return row.site_id if row is not None else ""

    def is_uep_busy(self) -> bool:
        """Return whether an off-GUI-thread UEP profile or snap request is active or queued."""

        return bool(
            self._uep_snap_busy
            or self._uep_snap_in_flight
            or self._uep_snap_pending is not None
            or self._uep_profile_in_flight
            or self._uep_profile_pending is not None
            or self._uep_debounce_timer.isActive()
        )

    def _active_hop(self) -> ExplorerHopOption | None:
        index = self._hop_combo.currentIndex()
        if 0 <= index < len(self._hops) and self._hops[index].key == self._active_hop_key:
            return self._hops[index]
        return None

    def _resolve_hop_structure(self, hop: ExplorerHopOption | None) -> Structure | None:
        if hop is not None and hop.structure is not None:
            return hop.structure
        return self._default_structure

    def _resolve_hop_uep_field(self, hop: ExplorerHopOption | None) -> UepField | None:
        if hop is not None and hop.uep_unavailable:
            return None
        if hop is not None and hop.uep_field is not None:
            return hop.uep_field
        return self._default_uep_field

    def set_structure(self, structure: Structure | None) -> None:
        """Set the default host or supercell structure displayed when a hop has no override."""

        self._default_structure = structure
        effective = self._resolve_hop_structure(self._active_hop())
        if (
            effective is self._structure
            and _structure_signature(effective) == self._viewer_structure_sig
        ):
            return
        self._cancel_pending_uep_snap()
        self._structure = effective
        self._resolve_active_endpoints()
        self._update_hop_summary_label(self._active_hop())
        self._sync_viewer_structure()
        if 0 <= self._active_candidate_index < len(self._candidates):
            self._select_candidate_index(self._active_candidate_index, preserve_coords=True)
        else:
            self._render_hop_without_candidate()

    def set_uep_field(self, uep_field: UepField | None) -> None:
        """Attach or clear the default UEP field used when a hop has no UEP override."""

        self._default_uep_field = uep_field
        effective = self._resolve_hop_uep_field(self._active_hop())
        if effective is self._uep_field:
            self._update_locus_action_states()
            return
        self._cancel_pending_uep_snap()
        self._uep_field = effective
        if self._active_state is not None and self._structure is not None:
            self._evaluate_and_apply(
                self._active_coords_ang,
                force_edits=False,
                in_place=True,
                debounce_uep=False,
            )
        elif (
            self._structure is not None
            and self._active_start_frac is not None
            and self._active_end_frac is not None
        ):
            self._render_hop_without_candidate()
        else:
            self._invalidate_uep_profile_requests()
        self._update_locus_action_states()

    def set_hops(
        self,
        hops: Sequence[ExplorerHopOption],
        *,
        selected_key: str = "",
        structure: Structure | None = None,
        uep_field: UepField | None = None,
        update_uep_field: bool = False,
    ) -> None:
        """Populate the hop selector and optionally select ``selected_key``."""

        self._cancel_pending_uep_snap()
        self._hops = list(hops)
        if structure is not None:
            self._default_structure = structure
        if update_uep_field or uep_field is not None:
            self._default_uep_field = uep_field

        target_key = selected_key.strip() or self._active_hop_key
        with QSignalBlocker(self._hop_combo):
            self._hop_combo.clear()
            for hop in self._hops:
                self._hop_combo.addItem(hop.label, hop.key)
            chosen_index = -1
            if self._hops:
                chosen_index = 0
                if target_key:
                    for index, hop in enumerate(self._hops):
                        if hop.key == target_key:
                            chosen_index = index
                            break
                self._hop_combo.setCurrentIndex(chosen_index)

        if 0 <= self._hop_combo.currentIndex() < len(self._hops):
            hop = self._hops[self._hop_combo.currentIndex()]
            self._apply_selected_hop(hop, emit_signal=False)
        else:
            self._structure = self._default_structure
            self._uep_field = self._default_uep_field
            self._active_hop_key = ""
            self._discovering_hop_key = ""
            self._raw_start_frac = None
            self._raw_end_frac = None
            self._active_start_frac = None
            self._active_end_frac = None
            self._hop_combo.setToolTip(
                "Select a symmetry-distinct muon hop to explore its transition-state loci."
            )
            self._hop_summary_label.setText("")
            self.set_candidates(())

    def set_hop_candidates(
        self,
        hop_key: str,
        candidates: Sequence[TransitionStateCandidate],
        *,
        selected_index: int = 0,
        uep_field: UepField | None = None,
        update_uep_field: bool = False,
        hop_symmetry: HopSymmetry | None = None,
        symmetry_label: str = "",
        catalogue_sites: Mapping[str, CatalogueSiteNote] | None = None,
    ) -> None:
        """Update the candidate loci for ``hop_key`` and refresh if it is currently selected.

        ``hop_symmetry`` is what the hop's symmetry search found: the line above the list.
        ``symmetry_label`` names the operations it used, for the model line.
        ``catalogue_sites`` words the catalogued sites the candidates match
        (``TransitionStateCandidate.catalogue_matches``), by key; when only they change,
        the selection and any edit are kept.
        """

        candidate_tuple = tuple(candidates)
        sites = dict(catalogue_sites or {})
        if update_uep_field and any(
            hop.key == hop_key and hop.uep_unavailable for hop in self._hops
        ):
            # A hop the UEP is not offered for neither sets nor clears it for the others.
            update_uep_field = False
            uep_field = None
        was_unavailable = bool(hop_key) and self._unavailable_hop_key == hop_key
        if was_unavailable:
            self._unavailable_hop_key = ""
            self._unavailable_reason = ""
            self.hop_availability_changed.emit(hop_key)
        for index, hop in enumerate(self._hops):
            if hop.key == hop_key:
                updated_hop = replace(
                    hop,
                    candidates=candidate_tuple,
                    hop_symmetry=hop_symmetry,
                    symmetry_label=symmetry_label,
                    catalogue_sites=sites,
                )
                if update_uep_field:
                    updated_hop = replace(updated_hop, uep_field=uep_field)
                self._hops[index] = updated_hop
                break
        if update_uep_field:
            self._default_uep_field = uep_field
        if self._discovering_hop_key == hop_key:
            self._discovering_hop_key = ""
        if self._failed_hop_key == hop_key:
            self._failed_hop_key = ""
            self._failed_reason = ""
        if hop_key == self._active_hop_key:
            displayed = _display_order(candidate_tuple)
            same_candidates = len(self._candidates) == len(displayed) and all(
                existing is incoming
                for existing, incoming in zip(self._candidates, displayed, strict=True)
            )
            effective_uep = (
                self._resolve_hop_uep_field(self._active_hop())
                if update_uep_field
                else self._uep_field
            )
            if same_candidates and (
                selected_index == 0 or selected_index == self._active_candidate_index
            ):
                if update_uep_field and effective_uep is not self._uep_field:
                    self.set_uep_field(uep_field)
                self._hop_symmetry = hop_symmetry
                self._model_label.setText(model_text(symmetry_label))
                if sites != self._catalogue_sites:
                    self._catalogue_sites = sites
                    self._refresh_catalogue_notes()
                elif was_unavailable:
                    self._update_reclassify_site_button()
                self._refresh_empty_states()
                return
            # The same discovered positions with other catalogue matches (which can move
            # a row out of Details) or catalogued-site candidates: keep the selected
            # candidate and where it was moved to.
            kept = self._kept_selection(displayed) if selected_index == 0 else None
            if kept is not None:
                selected_index = kept[0]
            self.set_candidates(
                candidate_tuple,
                uep_field=uep_field,
                update_uep_field=update_uep_field,
                selected_index=selected_index,
                hop_symmetry=hop_symmetry,
                symmetry_label=symmetry_label,
                catalogue_sites=sites,
            )
            self._restore_kept_edit(kept)

    def _kept_selection(
        self, displayed: Sequence[TransitionStateCandidate]
    ) -> tuple[int, tuple[float, ...]] | None:
        """Where the selected candidate is in ``displayed``, and where it was moved to.

        Only when ``displayed`` holds the same discovered positions as the list shown;
        else ``None``, and the list starts again from its first row.
        """

        state = self._active_state
        if state is None or not _same_positions(self._candidates, displayed):
            return None
        # By the unwrapped position: copies of one wrapped point can both be listed.
        position = state.candidate.unwrapped_fractional_position
        index = next(
            (i for i, c in enumerate(displayed) if c.unwrapped_fractional_position == position),
            -1,
        )
        return (index, self._active_coords_ang) if index >= 0 else None

    def _restore_kept_edit(self, kept: tuple[int, tuple[float, ...]] | None) -> None:
        if kept is not None and any(kept[1]) and self._active_candidate_index == kept[0]:
            self._active_coords_ang = kept[1]
            self._select_candidate_index(kept[0], preserve_coords=True)

    def set_hop_discovering(self, hop_key: str, discovering: bool) -> None:
        """Show or clear the in-progress candidate-discovery indicator for ``hop_key``."""

        if discovering:
            self._discovering_hop_key = hop_key
            if self._failed_hop_key == hop_key:
                self._failed_hop_key = ""
                self._failed_reason = ""
        elif self._discovering_hop_key == hop_key:
            self._discovering_hop_key = ""
        if hop_key == self._active_hop_key:
            self._refresh_empty_states()

    def set_hop_discovery_failed(self, hop_key: str, reason: str) -> None:
        """Say that discovering ``hop_key``'s loci failed, with ``Retry`` to try again."""

        if self._discovering_hop_key == hop_key:
            self._discovering_hop_key = ""
        was_unavailable = bool(hop_key) and self._unavailable_hop_key == hop_key
        if was_unavailable:
            self._unavailable_hop_key = ""
            self._unavailable_reason = ""
        self._failed_hop_key = hop_key
        self._failed_reason = (
            reason.strip().rstrip(".") + "." if reason.strip() else "unknown error."
        )
        if hop_key == self._active_hop_key:
            self._refresh_empty_states()
        if was_unavailable:
            self.hop_availability_changed.emit(hop_key)

    def set_hop_unavailable(self, hop_key: str, reason: str) -> None:
        """Say why no transition state is offered for ``hop_key``, as a state of the hop.

        Not a failed search: there is no ``Retry``, and no candidate is listed, so
        nothing can be saved for the hop.
        """

        if self._discovering_hop_key == hop_key:
            self._discovering_hop_key = ""
        if self._failed_hop_key == hop_key:
            self._failed_hop_key = ""
            self._failed_reason = ""
        changed = self.unavailable_reason_for(hop_key) != reason.strip()
        self._unavailable_hop_key = hop_key
        self._unavailable_reason = reason.strip()
        for index, hop in enumerate(self._hops):
            if hop.key == hop_key:
                self._hops[index] = replace(
                    hop, candidates=(), hop_symmetry=None, symmetry_label="", catalogue_sites={}
                )
                break
        if hop_key == self._active_hop_key:
            if self._candidates:
                self.set_candidates(())
            else:
                self._refresh_empty_states()
                self._update_locus_action_states()
        if changed:
            self.hop_availability_changed.emit(hop_key)

    def unavailable_reason_for(self, hop_key: str) -> str:
        """Why no transition state is offered for ``hop_key``; ``""`` when one can be."""

        return self._unavailable_reason if hop_key and self._unavailable_hop_key == hop_key else ""

    def discovery_failed_for(self, hop_key: str) -> bool:
        """Whether the last discovery of ``hop_key``'s loci failed."""

        return bool(hop_key) and self._failed_hop_key == hop_key

    def select_hop(self, hop_key: str) -> bool:
        """Select ``hop_key`` in the hop selector, as the user would; False when it is not listed."""

        for index, hop in enumerate(self._hops):
            if hop.key == hop_key:
                self._hop_combo.setCurrentIndex(index)
                return True
        return False

    def _on_retry_discovery_clicked(self) -> None:
        hop_key = self._failed_hop_key
        if hop_key:
            self.retry_discovery_requested.emit(hop_key)

    def set_candidates(
        self,
        candidates: Sequence[TransitionStateCandidate],
        *,
        structure: Structure | None = None,
        start_fractional: Sequence[float] | None = None,
        end_fractional: Sequence[float] | None = None,
        uep_field: UepField | None = None,
        update_uep_field: bool = False,
        selected_index: int = 0,
        hop_symmetry: HopSymmetry | None = None,
        symmetry_label: str = "",
        catalogue_sites: Mapping[str, CatalogueSiteNote] | None = None,
    ) -> None:
        """Populate the candidate loci table for the active hop and select ``selected_index``.

        Candidates keep their order, except that geometric extras (Voronoi and Wyckoff
        seeds no hop operation fixes) follow the rest under the collapsed ``Details``
        toggle; ``selected_index`` counts in that displayed order.
        """

        self._cancel_pending_uep_snap()
        if structure is not None:
            self._structure = structure
        if update_uep_field or uep_field is not None:
            active = self._active_hop()
            self._uep_field = None if active is not None and active.uep_unavailable else uep_field
        if start_fractional is not None and end_fractional is not None:
            self._set_active_endpoints(start_fractional, end_fractional)

        self._active_candidate_index = -1
        self._catalogue_sites = dict(catalogue_sites or {})
        self._candidates = _display_order(candidates)
        self._details_start = _details_start(self._candidates)
        self._hop_symmetry = hop_symmetry
        self._model_label.setText(model_text(symmetry_label))
        self._candidates_heading.setText(
            f"Candidate loci ({len(self._candidates)})" if self._candidates else "Candidate loci"
        )
        with QSignalBlocker(self._details_toggle):
            # The extras start collapsed; when they are all there is, there is no Details.
            self._details_toggle.setChecked(False)
        self._populate_candidates_table()
        self._refresh_empty_states()

        if self._candidates:
            clamped = max(0, min(int(selected_index), len(self._candidates) - 1))
            self._show_candidate_row(clamped)
            with QSignalBlocker(self._candidates_table):
                self._candidates_table.selectRow(clamped)
            self._select_candidate_index(clamped, preserve_coords=False)
        else:
            self._active_anchor_cart = None
            self._active_coords_ang = ()
            self._active_state = None
            self._cached_symmetry_lines = []
            self._sync_locus_controls_for_mode(None)
            self._sync_viewer_structure()
            self._render_hop_without_candidate()

    def set_saved_transition_states(
        self,
        rows: Sequence[SavedTransitionStateRow],
        *,
        selected_site_id: str = "",
    ) -> None:
        """Populate the ``Saved transition states`` table while preserving selection."""

        previous_id = selected_site_id.strip() or self.selected_saved_site_id()
        self._saved_rows = list(rows)
        self._saved_group.setTitle(
            f"Saved transition states ({len(self._saved_rows)})"
            if self._saved_rows
            else "Saved transition states"
        )

        with QSignalBlocker(self._saved_table):
            self._saved_table.setRowCount(len(self._saved_rows))
            for row_index, row in enumerate(self._saved_rows):
                values = (
                    row.label,
                    row.locus,
                    row.relaxation,
                    row.delta_energy_mev,
                    row.muon_force_ev_per_a,
                    row.hessian,
                    row.zpe_mev,
                )
                for col, text in enumerate(values):
                    set_workflow_table_item(self._saved_table, row_index, col, text)
                    item = self._saved_table.item(row_index, col)
                    if item is not None:
                        item.setToolTip(row.tooltip)
                self._apply_saved_row_styling(row_index, row)
            self._saved_table.resizeRowsToContents()

            selected_row_index = -1
            if previous_id:
                for row_index, row in enumerate(self._saved_rows):
                    if row.site_id == previous_id:
                        selected_row_index = row_index
                        break
            if selected_row_index >= 0:
                self._saved_table.selectRow(selected_row_index)
            else:
                self._saved_table.clearSelection()

        fit_table_height_to_rows(
            self._saved_table,
            minimum_rows=_MIN_SAVED_ROWS,
            maximum_rows=_MAX_SAVED_ROWS,
        )
        self._saved_empty_label.setVisible(not self._saved_rows)
        self._update_saved_action_states()
        # The table's own signal was blocked while it was rebuilt; say once what is
        # selected now, so a window acting on the selection (Link to this hop) follows.
        self.saved_selection_changed.emit()

    def clear(self) -> None:
        """Reset hops, candidates, structure, overlays, and plot."""

        self._cancel_pending_uep_snap()
        self._invalidate_uep_profile_requests()
        self._clear_edit_session()
        self._discovering_hop_key = ""
        self._failed_hop_key = ""
        self._failed_reason = ""
        self._unavailable_hop_key = ""
        self._unavailable_reason = ""
        self._uep_value_cache.clear()
        self._default_structure = None
        self._default_uep_field = None
        self._structure = None
        self._uep_field = None
        self.set_hops(())
        self._sync_viewer_structure()
        self.set_saved_transition_states(())

    def shutdown(self) -> None:
        """Explicitly tear down background timers and the embedded 3D viewer on disposal."""

        self._closed = True
        self._label_debounce_timer.stop()
        self._cancel_pending_uep_snap()
        self._invalidate_uep_profile_requests()
        self._worker_poll_timer.stop()
        self._shutdown_viewer()

    # ------------------------------------------------------------------
    # Qt lifecycle & theme events
    # ------------------------------------------------------------------

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if (
            is_theme_change_event(event)
            and hasattr(self, "_drawn_palette")
            and current_palette() != self._drawn_palette
        ):
            self._drawn_palette = current_palette()
            self._refresh_theme_visuals()
            self._sync_candidates_pane_minimum_width()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        self._sync_candidates_pane_minimum_width()
        reopened = self._closed
        self._closed = False
        if self._tab_order_dirty:
            self._tab_order_dirty = False
            set_screen_tab_order(self)
        if self._uep_profile_in_flight or self._uep_snap_in_flight:
            self._ensure_worker_poll_timer()
        if reopened:
            if self._active_state is not None:
                self._render_full_overlays_for_active_candidate()
                self._refresh_profile_plot(debounce_uep=False)
            elif self._active_start_frac is not None and self._active_end_frac is not None:
                self._render_hop_without_candidate()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        # Do not shut down AtomicStructureViewer on close so re-showing the explorer keeps
        # the 3D scene live; callers dispose explicitly via shutdown().
        self._closed = True
        self._label_debounce_timer.stop()
        self._cancel_pending_uep_snap()
        self._invalidate_uep_profile_requests()
        super().closeEvent(event)

    def _shutdown_viewer(self) -> None:
        viewer = getattr(self, "_viewer", None)
        if viewer is None:
            return
        try:
            viewer.shutdown()
        except RuntimeError:
            pass

    def _refresh_theme_visuals(self) -> None:
        # Refresh saved table status/warning brushes
        with QSignalBlocker(self._saved_table):
            for row_index, row in enumerate(self._saved_rows):
                self._apply_saved_row_styling(row_index, row)
        # Refresh 3D overlay colours (isosurface plane, axis lines, diamond marker)
        if self._active_state is not None:
            self._render_full_overlays_for_active_candidate()
        elif self._active_start_frac is not None and self._active_end_frac is not None:
            self._render_hop_without_candidate()

    # ------------------------------------------------------------------
    # Hop & candidate selection
    # ------------------------------------------------------------------

    def _on_hop_combo_changed(self, index: int) -> None:
        if 0 <= index < len(self._hops):
            self._apply_selected_hop(self._hops[index], emit_signal=True)

    def _apply_selected_hop(self, hop: ExplorerHopOption, *, emit_signal: bool) -> None:
        self._cancel_pending_uep_snap()
        self._clear_edit_session()
        changed = hop.key != self._active_hop_key
        self._active_hop_key = hop.key
        self._hop_combo.setToolTip(hop.label)
        if changed:
            # Another hop: fit the whole structure again, as opening the window does.
            self._viewer.frame_structure()

        self._structure = self._resolve_hop_structure(hop)
        self._uep_field = self._resolve_hop_uep_field(hop)

        self._set_active_endpoints(hop.start_fractional, hop.end_fractional)
        self._update_hop_summary_label(hop)

        # The same hop listed again (its name or another hop changed): keep the selected
        # candidate and any edit, as new catalogue matches do.
        kept = None if changed else self._kept_selection(_display_order(hop.candidates))
        self.set_candidates(
            hop.candidates,
            hop_symmetry=hop.hop_symmetry,
            symmetry_label=hop.symmetry_label,
            catalogue_sites=hop.catalogue_sites,
            selected_index=kept[0] if kept is not None else 0,
        )
        self._restore_kept_edit(kept)
        if emit_signal and changed:
            self.hop_changed.emit(hop.key)

    def _update_hop_summary_label(self, hop: ExplorerHopOption | None) -> None:
        if hop is None:
            self._hop_summary_label.setText("")
            return
        length_ang = hop.length_ang
        if (
            length_ang is None
            and self._structure is not None
            and self._active_start_frac is not None
            and self._active_end_frac is not None
        ):
            lattice = lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
            length_ang = float(
                np.linalg.norm((self._active_end_frac - self._active_start_frac) @ lattice)
            )
        self._hop_summary_label.setText(
            f"Chord {length_ang:.2f} Å" if length_ang is not None else ""
        )

    def _set_active_endpoints(
        self,
        start_fractional: Sequence[float],
        end_fractional: Sequence[float],
    ) -> None:
        start_arr = np.asarray(start_fractional, dtype=float).reshape(3)
        end_arr = np.asarray(end_fractional, dtype=float).reshape(3)
        self._raw_start_frac = (float(start_arr[0]), float(start_arr[1]), float(start_arr[2]))
        self._raw_end_frac = (float(end_arr[0]), float(end_arr[1]), float(end_arr[2]))
        self._resolve_active_endpoints()

    def _resolve_active_endpoints(self) -> None:
        if self._raw_start_frac is None or self._raw_end_frac is None:
            self._active_start_frac = None
            self._active_end_frac = None
            return
        if self._structure is not None:
            self._active_start_frac, self._active_end_frac = unwrapped_hop_endpoints(
                self._raw_start_frac, self._raw_end_frac, self._structure.lattice_vectors
            )
        else:
            self._active_start_frac = np.asarray(self._raw_start_frac, dtype=float)
            self._active_end_frac = np.asarray(self._raw_end_frac, dtype=float)

    def _candidate_metrics_text(
        self,
        candidate: TransitionStateCandidate,
        lattice: np.ndarray | None,
    ) -> tuple[str, str, str]:
        """``(to hop, clearance, path bend)`` for a candidate's row."""

        clearance_text = (
            f"{candidate.clearance_ang:.2f}"
            if math.isfinite(candidate.clearance_ang)
            else NO_VALUE_TEXT
        )
        distance = candidate.hop_distance_ang
        if distance is None and lattice is not None:
            distance = distance_to_hop_segment_ang(
                candidate.cartesian_position_ang,
                candidate.start_fractional,
                candidate.end_fractional,
                lattice,
            )
        distance_text = (
            f"{distance:.2f}" if distance is not None and math.isfinite(distance) else NO_VALUE_TEXT
        )
        angle_text = NO_VALUE_TEXT
        if lattice is not None:
            r_start = np.asarray(candidate.start_fractional, dtype=float) @ lattice
            r_end = np.asarray(candidate.end_fractional, dtype=float) @ lattice
            angle = _hop_bend_angle_deg(candidate.cartesian_position_ang, r_start, r_end)
            if angle is not None:
                angle_text = f"{round(angle):.0f}°"
        return distance_text, clearance_text, angle_text

    def _restore_candidate_row_metrics(self, row_index: int) -> None:
        if not (0 <= row_index < len(self._candidates)):
            return
        lattice = (
            lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
            if self._structure is not None
            else None
        )
        candidate = self._candidates[row_index]
        distance_text, clearance_text, angle_text = self._candidate_metrics_text(candidate, lattice)
        with QSignalBlocker(self._candidates_table):
            set_workflow_table_item(
                self._candidates_table,
                row_index,
                0,
                _candidate_display_name(
                    candidate, self._catalogue_sites, self._candidates_table.fontMetrics()
                ),
            )
            set_workflow_table_item(
                self._candidates_table, row_index, 1, candidate_verdict_text(candidate)
            )
            verdict_item = self._candidates_table.item(row_index, 1)
            if verdict_item is not None:
                verdict_item.setToolTip(
                    candidate_verdict_tooltip(candidate, catalogue=self._catalogue_sites)
                )
            set_workflow_table_item(
                self._candidates_table, row_index, _DISTANCE_COLUMN, distance_text
            )
            set_workflow_table_item(
                self._candidates_table, row_index, _CLEARANCE_COLUMN, clearance_text
            )
            clearance_item = self._candidates_table.item(row_index, _CLEARANCE_COLUMN)
            if clearance_item is not None:
                clearance_item.setToolTip(clearance_floor_note(candidate, None))
            set_workflow_table_item(self._candidates_table, row_index, _BEND_COLUMN, angle_text)

    def _populate_candidates_table(self) -> None:
        lattice = (
            lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
            if self._structure is not None
            else None
        )
        with QSignalBlocker(self._candidates_table):
            self._candidates_table.setRowCount(len(self._candidates))
            for row_index, cand in enumerate(self._candidates):
                distance_text, clearance_text, angle_text = self._candidate_metrics_text(
                    cand, lattice
                )
                values = (
                    _candidate_display_name(
                        cand, self._catalogue_sites, self._candidates_table.fontMetrics()
                    ),
                    candidate_verdict_text(cand),
                    distance_text,
                    clearance_text,
                    angle_text,
                )
                for col, text in enumerate(values):
                    set_workflow_table_item(self._candidates_table, row_index, col, text)
                name_item = self._candidates_table.item(row_index, 0)
                if name_item is not None:
                    name_item.setToolTip(f"Locus: {_candidate_locus_label(cand)}.")
                verdict_item = self._candidates_table.item(row_index, 1)
                if verdict_item is not None:
                    verdict_item.setToolTip(
                        candidate_verdict_tooltip(cand, catalogue=self._catalogue_sites)
                    )
                # Rows are reused across hops: set the tooltip either way.
                clearance_item = self._candidates_table.item(row_index, _CLEARANCE_COLUMN)
                if clearance_item is not None:
                    clearance_item.setToolTip(clearance_floor_note(cand, None))
            self._candidates_table.resizeRowsToContents()
        self._sync_details_rows()
        self._sync_candidates_pane_minimum_width()

    def _details_count(self) -> int:
        return len(self._candidates) - self._details_start

    def _sync_details_rows(self) -> None:
        """Hide or show the geometric extras below the main list, as the toggle says."""

        expanded = self._details_toggle.isChecked()
        self._details_toggle.setIcon(disclosure_icon(expanded))
        self._details_toggle.setText(
            DETAILS_TOGGLE_TEXT.format(count=plural(self._details_count(), "geometric candidate"))
        )
        # Every row: the table keeps a row hidden when its row count changes.
        for row_index in range(len(self._candidates)):
            self._candidates_table.setRowHidden(
                row_index, row_index >= self._details_start and not expanded
            )

    def _on_details_toggled(self, expanded: bool) -> None:
        self._sync_details_rows()
        if not expanded and self._active_candidate_index >= self._details_start:
            # The selected extra is hidden now: select the first candidate of the main list.
            if self._details_start > 0:
                self._candidates_table.selectRow(0)

    def _show_candidate_row(self, row_index: int) -> None:
        """Expand ``Details`` when ``row_index`` is one of the geometric extras."""

        if row_index >= self._details_start and not self._details_toggle.isChecked():
            self._details_toggle.setChecked(True)

    def _sync_candidates_pane_minimum_width(self) -> None:
        """Keep the candidate column wide enough for its table and its locus rows.

        The table's columns are protected from horizontal clipping, and the two rows of
        locus controls fit whole at their widest (a plane's u and v sliders and Save;
        the fractional coordinates and both snaps). Each row keeps the height of its
        tallest control, shown or not, so a point, line or plane moves nothing.
        """

        if not hasattr(self, "_candidates_pane"):
            return
        natural = table_natural_width(self._candidates_table)
        table_target = min(max(natural, 0), _CANDIDATES_PANE_MAX_MIN_WIDTH)
        gap = SPACING.sm
        sliders_row = (
            self._u_group.minimumSizeHint().width()
            + self._v_group.minimumSizeHint().width()
            + self._save_ts_button.sizeHint().width()
            + 2 * gap
        )
        coordinates_row = (
            self._frac_group.minimumSizeHint().width()
            + self._snap_clearance_button.sizeHint().width()
            + self._snap_uep_button.sizeHint().width()
            + 2 * gap
        )
        target = max(table_target, sliders_row, coordinates_row)
        if self._candidates_pane.minimumWidth() != target:
            self._candidates_pane.setMinimumWidth(target)
        for row, members in (
            (
                self._locus_inputs_row,
                (self._u_group, self._v_group, self._fixed_readout_label, self._save_ts_button),
            ),
            (
                self._coordinates_row,
                (self._frac_group, self._snap_clearance_button, self._snap_uep_button),
            ),
        ):
            height = max(member.sizeHint().height() for member in members)
            if row.minimumHeight() != height:
                row.setMinimumHeight(height)

    def _refresh_empty_states(self) -> None:
        has_hops = bool(self._hops) or bool(self._candidates)
        has_candidates = bool(self._candidates)
        is_discovering = bool(
            self._discovering_hop_key
            and self._discovering_hop_key == self._active_hop_key
            and not has_candidates
        )
        has_failed = bool(
            self._failed_hop_key
            and self._failed_hop_key == self._active_hop_key
            and not has_candidates
            and not is_discovering
        )
        unavailable = bool(
            self._unavailable_hop_key
            and self._unavailable_hop_key == self._active_hop_key
            and not has_candidates
        )
        self._candidates_table.setVisible(has_candidates)
        self._verdict_card.setVisible(has_candidates)
        self._candidates_empty_label.setVisible(not has_candidates)
        hop_line = (
            hop_symmetry_text(self._hop_symmetry, self._candidates)
            if not is_discovering and not has_failed and not unavailable
            else ""
        )
        self._hop_symmetry_label.setText(hop_line)
        self._hop_symmetry_label.setToolTip(
            _HOP_SYMMETRY_TOOLTIP.get(self._hop_symmetry, "")
            if self._hop_symmetry is not None
            else ""
        )
        self._hop_symmetry_label.setVisible(bool(hop_line))
        retry_shown = not self._retry_discovery_button.isHidden()
        self._retry_discovery_button.setVisible(has_failed)
        details_shown = not self._details_toggle.isHidden()
        details_wanted = has_candidates and self._details_count() > 0
        self._details_toggle.setVisible(details_wanted)
        if (retry_shown != has_failed or details_shown != details_wanted) and self.isVisible():
            set_screen_tab_order(self.window())
        if is_discovering:
            self._candidates_empty_label.setText(_DISCOVERING_CANDIDATES_MESSAGE)
        elif unavailable:
            self._candidates_empty_label.setText(self._unavailable_reason)
        elif has_failed:
            self._candidates_empty_label.setText(
                _DISCOVERY_FAILED_MESSAGE.format(reason=self._failed_reason)
            )
        else:
            self._candidates_empty_label.setText(
                _EMPTY_CANDIDATES_MESSAGE if has_hops else _EMPTY_HOPS_MESSAGE
            )

    def _on_candidate_selection_changed(self) -> None:
        selected_rows = sorted({index.row() for index in self._candidates_table.selectedIndexes()})
        if not selected_rows:
            return
        row_index = selected_rows[0]
        if 0 <= row_index < len(self._candidates) and row_index != self._active_candidate_index:
            self._select_candidate_index(row_index, preserve_coords=False)

    def _clear_edit_session(self) -> None:
        self._frac_edit_session = None
        self._last_frac_preview_input = None

    def _clear_locus_editor_focus(self) -> None:
        for editor in (self._u_edit, self._v_edit, *self._frac_edits):
            if editor.hasFocus():
                editor.clearFocus()

    def _select_candidate_index(self, index: int, *, preserve_coords: bool) -> None:
        self._cancel_pending_uep_snap()
        self._clear_edit_session()
        previous_index = self._active_candidate_index
        if 0 <= previous_index < len(self._candidates) and previous_index != index:
            self._restore_candidate_row_metrics(previous_index)

        candidate = self._candidates[index]
        self._active_candidate_index = index
        self._active_anchor_cart = np.asarray(candidate.cartesian_position_ang, dtype=float).copy()
        self._set_active_endpoints(candidate.start_fractional, candidate.end_fractional)

        dim = int(candidate.locus_dimension)
        if not preserve_coords or len(self._active_coords_ang) != dim:
            self._active_coords_ang = (0.0,) * dim

        self._refreshing_controls = True
        try:
            self._clear_locus_editor_focus()
            self._configure_slider_bounds(candidate)
            self._sync_locus_controls_for_mode(dim)
        finally:
            self._refreshing_controls = False
        self._sync_viewer_structure()

        if self._structure is not None:
            self._evaluate_and_apply(
                self._active_coords_ang,
                force_edits=True,
                in_place=False,
                debounce_uep=False,
            )
        else:
            self._active_state = None
            self._invalidate_uep_profile_requests()
            self._profile_plot.clear_profile()
            self._update_locus_action_states()

    def _configure_slider_bounds(self, candidate: TransitionStateCandidate) -> None:
        dim = int(candidate.locus_dimension)
        half_span = 1.5
        if self._structure is not None:
            lattice = lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
            r_start = np.asarray(candidate.start_fractional, dtype=float) @ lattice
            r_end = np.asarray(candidate.end_fractional, dtype=float) @ lattice
            hop_len = float(np.linalg.norm(r_end - r_start))
            shortest = shortest_translation_length(lattice, error=EnergyBarrierError)
            half_span = float(max(0.55 * hop_len, min(0.45 * shortest, 2.25), 0.75))

        bounds = [(-half_span, half_span) for _ in range(max(dim, 2))]
        self._slider_bounds = bounds
        for axis, (slider, edit) in enumerate(
            ((self._u_slider, self._u_edit), (self._v_slider, self._v_edit))
        ):
            low, high = bounds[axis]
            with QSignalBlocker(slider), QSignalBlocker(edit):
                slider.setRange(
                    int(round(low * _SLIDER_RESOLUTION)),
                    int(round(high * _SLIDER_RESOLUTION)),
                )

    def _sync_locus_controls_for_mode(self, dimension: int | None) -> None:
        changed = dimension != self._locus_ui_mode
        self._locus_ui_mode = dimension

        was_refreshing = self._refreshing_controls
        self._refreshing_controls = True
        try:
            self._clear_edit_session()
            self._clear_locus_editor_focus()
            self._fixed_readout_label.setVisible(dimension == 0)
            self._u_group.setVisible(dimension in (1, 2))
            self._v_group.setVisible(dimension == 2)
            self._frac_group.setVisible(dimension in (1, 2, 3))
            if dimension is None:
                self._verdict_card.clear()
        finally:
            self._refreshing_controls = was_refreshing

        self._update_locus_action_states()
        if changed:
            if self.isVisible():
                self._tab_order_dirty = False
                set_screen_tab_order(self)
            else:
                self._tab_order_dirty = True

    def _update_locus_action_states(self) -> None:
        has_active = self._active_state is not None and self._structure is not None
        dim = self._active_state.candidate.locus_dimension if has_active else None
        is_movable = has_active and dim is not None and dim > 0

        self._snap_clearance_button.setEnabled(is_movable)
        if not has_active:
            self._snap_clearance_button.setToolTip(
                "Select a candidate locus to snap to maximum host-atom clearance."
            )
        elif dim == 0:
            self._snap_clearance_button.setToolTip("This candidate is a fixed 0D symmetry point.")
        else:
            self._snap_clearance_button.setToolTip(
                "Move along the active locus to maximise distance from host atoms."
            )

        has_uep = self._uep_field is not None
        self._snap_uep_button.setText(
            _SNAP_UEP_BUSY_LABEL if self._uep_snap_busy else _SNAP_UEP_LABEL
        )
        self._snap_uep_button.setEnabled(is_movable and has_uep and not self._uep_snap_busy)
        if self._uep_snap_busy:
            self._snap_uep_button.setToolTip("Searching the active locus for the UEP optimum…")
        elif not has_uep:
            active_hop = self._active_hop()
            self._snap_uep_button.setToolTip(
                active_hop.uep_unavailable
                if active_hop is not None and active_hop.uep_unavailable
                else "Load a UEP potential on the UEP page to snap to the UEP optimum."
            )
        elif not has_active:
            self._snap_uep_button.setToolTip("Select a candidate locus to snap to the UEP optimum.")
        elif dim == 0:
            self._snap_uep_button.setToolTip("This candidate is a fixed 0D symmetry point.")
        else:
            self._snap_uep_button.setToolTip(
                "Move along the active locus to the UEP saddle or minimum."
            )

        self._save_ts_button.setEnabled(has_active)
        unavailable = self.unavailable_reason_for(self._active_hop_key)
        if unavailable and not has_active:
            self._save_ts_button.setToolTip(unavailable)
        elif has_active:
            self._save_ts_button.setToolTip(
                "Save this candidate position as a transition state in the Site catalogue."
            )
        else:
            self._save_ts_button.setToolTip(
                "Select a candidate locus to save it as a transition state."
            )
        self._update_reclassify_site_button()

    def _reclassify_offer(self) -> ReclassifySiteOffer:
        return reclassify_site_offer(
            self._active_state,
            self._catalogue_sites,
            hop_not_valid=bool(self.unavailable_reason_for(self._active_hop_key)),
        )

    def _update_reclassify_site_button(self) -> None:
        offer = self._reclassify_offer()
        self._reclassify_site_button.setEnabled(offer.enabled)
        self._reclassify_site_button.setToolTip(offer.tooltip)

    def _emit_reclassify_site(self) -> None:
        offer = self._reclassify_offer()
        if offer.enabled and self._active_hop_key:
            self.reclassify_site_requested.emit(self._active_hop_key, offer.site_key)

    # ------------------------------------------------------------------
    # Interactive locus updates & snapping
    # ------------------------------------------------------------------

    def _on_slider_changed(self, _value: int) -> None:
        if self._refreshing_controls or self._active_state is None or self._structure is None:
            return
        self._clear_edit_session()
        self._cancel_pending_uep_snap()
        dim = int(self._active_state.candidate.locus_dimension)
        if dim == 1:
            coords: tuple[float, ...] = (self._u_slider.value() / _SLIDER_RESOLUTION,)
        elif dim == 2:
            coords = (
                self._u_slider.value() / _SLIDER_RESOLUTION,
                self._v_slider.value() / _SLIDER_RESOLUTION,
            )
        else:
            return
        self._evaluate_and_apply(coords, force_edits=True, in_place=True, debounce_uep=True)

    def _on_locus_offset_edit_changed(self, _value: float) -> None:
        if self._refreshing_controls:
            return
        self._clear_edit_session()
        self._apply_locus_offset_edits(force_edits=False, debounce_uep=True)

    def _on_locus_offset_editing_finished(self) -> None:
        if self._refreshing_controls:
            return
        if not (self._u_edit.isModified() or self._v_edit.isModified()):
            # Focus passing through without an edit is no move.
            return
        self._u_edit.setModified(False)
        self._v_edit.setModified(False)
        self._clear_edit_session()
        self._apply_locus_offset_edits(force_edits=True, debounce_uep=False)

    def _apply_locus_offset_edits(self, *, force_edits: bool, debounce_uep: bool) -> None:
        if self._active_state is None or self._structure is None:
            return
        self._cancel_pending_uep_snap()
        dim = int(self._active_state.candidate.locus_dimension)
        if dim == 1:
            coords: tuple[float, ...] = (self._u_edit.value(),)
        elif dim == 2:
            coords = (self._u_edit.value(), self._v_edit.value())
        else:
            return
        self._evaluate_and_apply(
            coords, force_edits=force_edits, in_place=True, debounce_uep=debounce_uep
        )

    def _on_fractional_edit_changed(self, axis_index: int, _value: float) -> None:
        if (
            self._refreshing_controls
            or self._active_state is None
            or self._structure is None
            or self._active_anchor_cart is None
        ):
            return
        if self._frac_edits[axis_index].hasFocus():
            if self._frac_edit_session is None or self._frac_edit_session[0] != axis_index:
                self._frac_edit_session = (
                    axis_index,
                    self._active_state.unwrapped_fractional_position,
                )
            baseline = list(self._frac_edit_session[1])
            baseline[axis_index] = self._frac_edits[axis_index].value()
            f_target = (float(baseline[0]), float(baseline[1]), float(baseline[2]))
        else:
            self._frac_edit_session = None
            f_target = (
                float(self._frac_edits[0].value()),
                float(self._frac_edits[1].value()),
                float(self._frac_edits[2].value()),
            )
        self._last_frac_preview_input = f_target
        self._project_and_apply_fractional(f_target, force_edits=False, debounce_uep=True)

    def _on_fractional_editing_finished(self, axis_index: int) -> None:
        if (
            self._refreshing_controls
            or self._active_state is None
            or self._structure is None
            or self._active_anchor_cart is None
        ):
            return
        edit = self._frac_edits[axis_index]
        if (
            not edit.isModified()
            and self._frac_edit_session is None
            and self._last_frac_preview_input is None
        ):
            # Focus passing through without an edit: the field shows the position
            # rounded, and committing that would move the candidate.
            return
        edit.setModified(False)
        if self._frac_edit_session is not None and self._frac_edit_session[0] == axis_index:
            baseline = list(self._frac_edit_session[1])
            baseline[axis_index] = self._frac_edits[axis_index].value()
            f_target = (float(baseline[0]), float(baseline[1]), float(baseline[2]))
            self._frac_edit_session = None
        else:
            f_target = (
                float(self._frac_edits[0].value()),
                float(self._frac_edits[1].value()),
                float(self._frac_edits[2].value()),
            )

        if self._last_frac_preview_input is not None and np.allclose(
            f_target, self._last_frac_preview_input, rtol=0.0, atol=1e-12
        ):
            # The typed input was already projected during live editing; snap displayed text to
            # the committed projected point without moving it a second time.
            self._last_frac_preview_input = None
            self._force_refresh_fractional_edits(self._active_state.unwrapped_fractional_position)
            if self._uep_debounce_timer.isActive():
                self._uep_debounce_timer.stop()
                self._dispatch_pending_uep_profile()
            return

        self._last_frac_preview_input = None
        self._project_and_apply_fractional(f_target, force_edits=True, debounce_uep=False)

    def _force_refresh_fractional_edits(self, coordinates: Sequence[float]) -> None:
        was_refreshing = self._refreshing_controls
        self._refreshing_controls = True
        try:
            for edit, coord in zip(self._frac_edits, coordinates, strict=True):
                with QSignalBlocker(edit):
                    edit.refresh_value(float(coord), force=True)
        finally:
            self._refreshing_controls = was_refreshing

    def _project_and_apply_fractional(
        self,
        target_fractional: tuple[float, float, float],
        *,
        force_edits: bool,
        debounce_uep: bool,
    ) -> None:
        if (
            self._active_state is None
            or self._structure is None
            or self._active_anchor_cart is None
        ):
            return
        self._cancel_pending_uep_snap()
        candidate = self._active_state.candidate
        dim = int(candidate.locus_dimension)
        if dim <= 0:
            return

        lattice = lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
        f_target = np.asarray(target_fractional, dtype=float)
        if not np.all(np.isfinite(f_target)):
            return

        r_target = f_target @ lattice
        # Project orthogonally onto the locus tangent basis so 1D/2D candidates never leave
        # their symmetry element, while 3D (orthonormal 3x3 basis) reproduces r_target exactly.
        coords_arr = (r_target - self._active_anchor_cart) @ candidate.locus.basis_cartesian.T
        coords = tuple(float(v) for v in coords_arr.reshape(-1))
        self._evaluate_and_apply(
            coords, force_edits=force_edits, in_place=True, debounce_uep=debounce_uep
        )

    def _on_snap_max_clearance(self) -> None:
        if (
            self._active_state is None
            or self._structure is None
            or self._active_anchor_cart is None
        ):
            return
        self._clear_edit_session()
        self._cancel_pending_uep_snap()
        candidate = self._active_state.candidate
        try:
            evaluation = snap_locus_to_max_clearance(
                candidate.locus,
                self._structure,
                start_fractional=candidate.start_fractional,
                end_fractional=candidate.end_fractional,
                anchor_cartesian_ang=self._active_anchor_cart,
                uep_field=None,
                order_origin_fractional=(
                    None if candidate.site_judge is None else candidate.site_judge.frame_drift
                ),
            )
        except EnergyBarrierError:
            return
        self._apply_evaluation(evaluation, force_edits=True, in_place=True, debounce_uep=False)

    def _on_snap_uep(self) -> None:
        if (
            self._uep_snap_busy
            or self._active_state is None
            or self._structure is None
            or self._active_anchor_cart is None
            or self._uep_field is None
        ):
            return
        candidate = self._active_state.candidate
        if int(candidate.locus_dimension) <= 0:
            return
        self._clear_edit_session()
        self._uep_snap_generation += 1
        generation = self._uep_snap_generation
        self._uep_snap_busy = True
        self._update_locus_action_states()

        anchor_tuple = (
            float(self._active_anchor_cart[0]),
            float(self._active_anchor_cart[1]),
            float(self._active_anchor_cart[2]),
        )
        self._uep_snap_pending = _UepSnapRequest(
            generation=generation,
            candidate=candidate,
            structure=self._structure,
            uep_field=self._uep_field,
            anchor_cartesian=anchor_tuple,
        )
        if not self._uep_snap_in_flight:
            self._dispatch_pending_uep_snap()

    def _dispatch_pending_uep_snap(self) -> None:
        request = self._uep_snap_pending
        self._uep_snap_pending = None
        if (
            self._closed
            or request is None
            or request.generation != self._uep_snap_generation
            or self._uep_snap_in_flight
        ):
            return
        self._uep_snap_in_flight = True
        self._ensure_worker_poll_timer()
        threading.Thread(
            target=_uep_snap_worker_entry,
            args=(request, self._uep_snap_mailbox),
            name="mufinder-ts-uep-snap",
            daemon=True,
        ).start()

    def _on_uep_snap_ready(self, generation: int, evaluation: object) -> None:
        self._uep_snap_in_flight = False
        if not self._closed and generation == self._uep_snap_generation:
            self._uep_snap_busy = False
            if isinstance(evaluation, LocusEvaluation):
                if evaluation.uep_potential_ev is not None:
                    cache_key = self._uep_cache_key_for(evaluation.unwrapped_fractional_position)
                    if cache_key is not None:
                        self._remember_uep_value(cache_key, evaluation.uep_potential_ev)
                self._apply_evaluation(
                    evaluation,
                    force_edits=True,
                    in_place=True,
                    debounce_uep=False,
                )
            else:
                self._update_locus_action_states()
        if not self._closed and self._uep_snap_pending is not None:
            self._dispatch_pending_uep_snap()

    def _cancel_pending_uep_snap(self) -> None:
        self._uep_snap_generation += 1
        self._uep_snap_pending = None
        if self._uep_snap_busy:
            self._uep_snap_busy = False
            self._update_locus_action_states()

    def _invalidate_uep_profile_requests(self) -> None:
        self._uep_profile_generation += 1
        self._uep_profile_pending = None
        self._uep_debounce_timer.stop()

    def _ensure_worker_poll_timer(self) -> None:
        if not self._worker_poll_timer.isActive():
            self._worker_poll_timer.start()

    def _poll_worker_mailboxes(self) -> None:
        for generation, payload in self._uep_profile_mailbox.drain():
            self._on_uep_profile_ready(generation, payload)
        for generation, payload in self._uep_snap_mailbox.drain():
            self._on_uep_snap_ready(generation, payload)
        if not self._uep_profile_in_flight and not self._uep_snap_in_flight:
            self._worker_poll_timer.stop()

    def _schedule_uep_profile_request(
        self,
        request: _UepProfileRequest,
        *,
        debounce: bool,
    ) -> None:
        self._uep_profile_pending = request
        if self._uep_profile_in_flight:
            return
        if debounce:
            self._uep_debounce_timer.start()
        else:
            self._uep_debounce_timer.stop()
            self._dispatch_pending_uep_profile()

    def _dispatch_pending_uep_profile(self) -> None:
        request = self._uep_profile_pending
        self._uep_profile_pending = None
        if (
            self._closed
            or request is None
            or request.generation != self._uep_profile_generation
            or self._uep_profile_in_flight
        ):
            return
        self._uep_profile_in_flight = True
        self._ensure_worker_poll_timer()
        threading.Thread(
            target=_uep_profile_worker_entry,
            args=(request, self._uep_profile_mailbox),
            name="mufinder-ts-uep-profile",
            daemon=True,
        ).start()

    def _on_uep_profile_ready(self, generation: int, result: object) -> None:
        self._uep_profile_in_flight = False
        if (
            not self._closed
            and generation == self._uep_profile_generation
            and isinstance(result, _UepProfileResult)
        ):
            if result.uep_cache_key is not None and result.ts_uep_ev is not None:
                self._remember_uep_value(result.uep_cache_key, result.ts_uep_ev)

            # Apply the completed plot BEFORE notifying listeners so a synchronous listener that
            # changes hops or clears the UEP field is never overwritten by this older profile.
            self._profile_plot.set_profiles(
                result.clearance_profile,
                uep_profile=result.uep_profile,
                ts_reaction_coord=result.s_ts,
                ts_clearance_ang=result.ts_clearance_ang,
                ts_uep_mev=result.ts_uep_mev,
            )
            if self._active_state is not None and result.ts_uep_ev is not None:
                if self._active_state.uep_potential_ev != result.ts_uep_ev:
                    self._active_state = replace(
                        self._active_state, uep_potential_ev=result.ts_uep_ev
                    )
                    self._refresh_metrics_label(self._active_state)
                    self.candidate_state_changed.emit(self._active_state)
        if not self._closed and self._uep_profile_pending is not None:
            self._dispatch_pending_uep_profile()

    def _uep_cache_key_for(
        self,
        unwrapped_fractional: Sequence[float],
    ) -> tuple[Any, ...] | None:
        if self._uep_field is None or self._structure is None:
            return None
        return (
            id(self._uep_field),
            _structure_signature(self._structure),
            tuple(round(float(v), 8) for v in unwrapped_fractional),
        )

    def _remember_uep_value(self, key: tuple[Any, ...], value_ev: float) -> None:
        if not math.isfinite(value_ev):
            return
        if len(self._uep_value_cache) >= _UEP_CACHE_MAX_SIZE and key not in self._uep_value_cache:
            oldest = next(iter(self._uep_value_cache))
            del self._uep_value_cache[oldest]
        self._uep_value_cache[key] = float(value_ev)

    def _judge_while_dragging(
        self, candidate: TransitionStateCandidate, unwrapped: Sequence[float]
    ) -> PositionSymmetry:
        """The verdict now, and the label the row showed until the label lookup runs."""

        judged = candidate.site_judge.judge(unwrapped, label=False)
        if judged.labelled:
            return judged
        if not judged.determined:
            # Nothing to look up: an undetermined position has no label.
            return PositionSymmetry(site=judged.site, wyckoff_label="", site_symmetry_symbol=None)
        previous = self._active_state
        shown = (
            previous.displayed_candidate
            if previous is not None and previous.candidate is candidate
            else candidate
        )
        self._label_debounce_timer.start()
        return replace(
            judged,
            wyckoff_label=shown.wyckoff_label,
            site_symmetry_symbol=shown.site_symmetry_symbol,
        )

    def _apply_pending_label(self) -> None:
        """Look up the Wyckoff label of a moved position once it has settled."""

        self._label_debounce_timer.stop()
        state = self._active_state
        if (
            self._closed
            or state is None
            or state.position_symmetry is None
            or state.position_symmetry.labelled
            or state.candidate.site_judge is None
        ):
            return
        labelled = state.candidate.site_judge.judge(state.unwrapped_fractional_position)
        state = replace(state, position_symmetry=labelled)
        self._active_state = state
        row = self._active_candidate_index
        if 0 <= row < self._candidates_table.rowCount():
            with QSignalBlocker(self._candidates_table):
                set_workflow_table_item(
                    self._candidates_table,
                    row,
                    0,
                    _state_display_name(
                        state, self._catalogue_sites, self._candidates_table.fontMetrics()
                    ),
                )
        self.candidate_state_changed.emit(state)

    def _on_save_transition_state(self) -> None:
        # A label still to be looked up is looked up now, so the save carries it.
        self._apply_pending_label()
        state = self._active_state
        if state is None:
            return
        cand = state.candidate
        uep_potential_ev = state.uep_potential_ev
        if (
            uep_potential_ev is None
            and self._uep_field is not None
            and self._structure is not None
            and self._active_anchor_cart is not None
        ):
            cache_key = self._uep_cache_key_for(state.unwrapped_fractional_position)
            if cache_key is not None and cache_key in self._uep_value_cache:
                uep_potential_ev = self._uep_value_cache[cache_key]
            else:
                try:
                    point_eval = evaluate_locus_position(
                        cand.locus,
                        state.locus_coordinates_ang,
                        self._structure,
                        anchor_cartesian_ang=self._active_anchor_cart,
                        start_fractional=cand.start_fractional,
                        end_fractional=cand.end_fractional,
                        uep_field=self._uep_field,
                    )
                    uep_potential_ev = point_eval.uep_potential_ev
                    if cache_key is not None and uep_potential_ev is not None:
                        self._remember_uep_value(cache_key, uep_potential_ev)
                except Exception:  # noqa: BLE001 - still emit save payload if UEP fails
                    uep_potential_ev = None
            if uep_potential_ev is not None:
                state = replace(state, uep_potential_ev=uep_potential_ev)
                self._active_state = state
                self._refresh_metrics_label(state)

        # The relaxation constraint (the locus) and the methods are the candidate's; the
        # site evidence is that of the position being saved.
        normals = tuple(
            (float(row[0]), float(row[1]), float(row[2]))
            for row in np.asarray(cand.locus.constraint_normals_cartesian, dtype=float).reshape(
                -1, 3
            )
        )
        site_evidence = state.displayed_candidate
        moved = state.position_symmetry
        if moved is not None:
            exchanges_endpoints = moved.exchanges_endpoints
            stabilizer_order = moved.stabilizer_order
        elif cand.verdict is SiteVerdict.SYMMETRY_UNDETERMINED:
            # Never judged at a known symmetry: nothing is established to save.
            exchanges_endpoints = None
            stabilizer_order = None
        else:
            exchanges_endpoints = bool(cand.exchanges_endpoints)
            stabilizer_order = int(cand.stabilizer_order)
        payload = TransitionStateSavePayload(
            hop_key=state.hop_key,
            fractional_position=state.fractional_position,
            unwrapped_fractional_position=state.unwrapped_fractional_position,
            cartesian_position_ang=state.cartesian_position_ang,
            start_fractional=cand.start_fractional,
            end_fractional=cand.end_fractional,
            locus_dimension=int(cand.locus_dimension),
            symmetry_constraint_count=int(cand.symmetry_constraint_count),
            constraint_normals_cartesian=normals,
            wyckoff_label=site_evidence.wyckoff_label,
            site_symmetry_symbol=site_evidence.site_symmetry_symbol,
            source=cand.source,
            clearance_ang=float(state.clearance_ang),
            uep_potential_ev=uep_potential_ev,
            hop_angle_deg=state.hop_angle_deg,
            exchanges_endpoints=exchanges_endpoints,
            stabilizer_order=stabilizer_order,
            locus_coordinates_ang=state.locus_coordinates_ang,
        )
        self.save_transition_state_requested.emit(payload)

    def _evaluate_and_apply(
        self,
        coordinates_ang: Sequence[float],
        *,
        force_edits: bool,
        in_place: bool,
        debounce_uep: bool = False,
    ) -> None:
        if (
            self._structure is None
            or self._active_anchor_cart is None
            or not (0 <= self._active_candidate_index < len(self._candidates))
        ):
            return
        candidate = self._candidates[self._active_candidate_index]
        # Keep the GUI thread free of UEP evaluation; UEP values are resolved asynchronously.
        evaluation = evaluate_locus_position(
            candidate.locus,
            coordinates_ang,
            self._structure,
            anchor_cartesian_ang=self._active_anchor_cart,
            start_fractional=candidate.start_fractional,
            end_fractional=candidate.end_fractional,
            uep_field=None,
        )
        self._apply_evaluation(
            evaluation,
            force_edits=force_edits,
            in_place=in_place,
            debounce_uep=debounce_uep,
        )

    def _refresh_metrics_label(self, state: ExplorerCandidateState) -> None:
        clearance_text = (
            f"{state.clearance_ang:.2f}" if math.isfinite(state.clearance_ang) else NO_VALUE_TEXT
        )
        angle_text = (
            f"{round(state.hop_angle_deg):.0f}°"
            if state.hop_angle_deg is not None
            else NO_VALUE_TEXT
        )
        summary_parts = [f"Clearance {clearance_text} Å", f"{PATH_BEND_HEADER} {angle_text}"]
        if state.uep_potential_ev is not None and math.isfinite(state.uep_potential_ev):
            summary_parts.append(
                f"{_UEP_QUANTITY_LABEL} {state.uep_potential_ev * MEV_PER_EV:+.0f} meV"
            )
        self._metrics_label.setText("  ·  ".join(summary_parts))
        site = state.site
        below_floor = _state_below_floor(state)
        verdict = site.verdict if site is not None else state.candidate.verdict
        moved = _state_moved(state)
        # The matches are of the position discovery found.
        catalogue = None if moved else self._catalogue_sites
        self._verdict_card.set_verdict(
            VERDICT_TEXT[verdict],
            candidate_verdict_sentence(state.candidate, site=site, below_floor=below_floor),
            _VERDICT_TONE[verdict],
            note=catalogue_card_note(state.candidate, catalogue) if catalogue else None,
            tooltip=candidate_verdict_tooltip(
                state.candidate,
                site=site,
                below_floor=below_floor,
                moved=moved,
                catalogue=self._catalogue_sites,
            ),
        )

    def _refresh_catalogue_notes(self) -> None:
        """Word the catalogue matches again: every row's tooltip, and the card."""

        for row_index, candidate in enumerate(self._candidates):
            if row_index == self._active_candidate_index and self._active_state is not None:
                continue
            name_item = self._candidates_table.item(row_index, 0)
            if name_item is not None:
                name_item.setText(
                    _candidate_display_name(
                        candidate, self._catalogue_sites, self._candidates_table.fontMetrics()
                    )
                )
            item = self._candidates_table.item(row_index, 1)
            if item is not None:
                item.setToolTip(
                    candidate_verdict_tooltip(candidate, catalogue=self._catalogue_sites)
                )
        state = self._active_state
        if state is not None:
            name_item = self._candidates_table.item(self._active_candidate_index, 0)
            if name_item is not None:
                name_item.setText(
                    _state_display_name(
                        state, self._catalogue_sites, self._candidates_table.fontMetrics()
                    )
                )
            item = self._candidates_table.item(self._active_candidate_index, 1)
            if item is not None:
                item.setToolTip(
                    candidate_verdict_tooltip(
                        state.candidate,
                        site=state.site,
                        below_floor=_state_below_floor(state),
                        moved=_state_moved(state),
                        catalogue=self._catalogue_sites,
                    )
                )
            self._refresh_metrics_label(state)
        self._update_reclassify_site_button()

    def _apply_evaluation(
        self,
        evaluation: LocusEvaluation,
        *,
        force_edits: bool,
        in_place: bool,
        debounce_uep: bool = False,
    ) -> None:
        if self._structure is None or not (
            0 <= self._active_candidate_index < len(self._candidates)
        ):
            return
        candidate = self._candidates[self._active_candidate_index]
        lattice = lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
        r_start = np.asarray(candidate.start_fractional, dtype=float) @ lattice
        r_end = np.asarray(candidate.end_fractional, dtype=float) @ lattice
        angle = _hop_bend_angle_deg(evaluation.cartesian_position_ang, r_start, r_end)

        self._active_coords_ang = tuple(float(v) for v in evaluation.coordinates_ang)
        uep_ev = evaluation.uep_potential_ev
        cache_key = self._uep_cache_key_for(evaluation.unwrapped_fractional_position)
        if uep_ev is None and cache_key is not None and cache_key in self._uep_value_cache:
            uep_ev = self._uep_value_cache[cache_key]
        elif uep_ev is not None and cache_key is not None:
            self._remember_uep_value(cache_key, uep_ev)

        moved = not np.allclose(
            evaluation.cartesian_position_ang, candidate.cartesian_position_ang, atol=1e-6
        )
        # The site symmetry follows the position; the locus the user moves it along and
        # the methods that found it stay the candidate's.
        position_symmetry = None
        if moved and candidate.site_judge is not None:
            if debounce_uep:
                position_symmetry = self._judge_while_dragging(
                    candidate, evaluation.unwrapped_fractional_position
                )
            else:
                self._label_debounce_timer.stop()
                position_symmetry = candidate.site_judge.judge(
                    evaluation.unwrapped_fractional_position
                )
        state = ExplorerCandidateState(
            hop_key=self._active_hop_key,
            candidate_index=self._active_candidate_index,
            candidate=candidate,
            locus_coordinates_ang=self._active_coords_ang,
            fractional_position=evaluation.fractional_position,
            unwrapped_fractional_position=evaluation.unwrapped_fractional_position,
            cartesian_position_ang=evaluation.cartesian_position_ang,
            clearance_ang=float(evaluation.clearance_ang),
            uep_potential_ev=uep_ev,
            hop_angle_deg=angle,
            path_length_ang=evaluation.path_length_ang,
            reaction_coordinate=evaluation.reaction_coordinate,
            lateral_offset_ang=evaluation.lateral_offset_ang,
            position_symmetry=position_symmetry,
        )
        self._active_state = state

        # Sync numeric controls without re-triggering signal loops.
        was_refreshing = self._refreshing_controls
        self._refreshing_controls = True
        try:
            dim = int(candidate.locus_dimension)
            if dim == 0:
                fx, fy, fz = state.fractional_position
                self._fixed_readout_label.setText(f"Fixed point: ({fx:.4f}, {fy:.4f}, {fz:.4f})")
            if dim >= 1 and dim <= 2:
                self._sync_slider_and_edit(
                    axis=0,
                    value=self._active_coords_ang[0],
                    slider=self._u_slider,
                    edit=self._u_edit,
                    force_edit=force_edits,
                )
            if dim == 2:
                self._sync_slider_and_edit(
                    axis=1,
                    value=self._active_coords_ang[1],
                    slider=self._v_slider,
                    edit=self._v_edit,
                    force_edit=force_edits,
                )
            if dim in (1, 2, 3):
                # Display unwrapped coordinates so editing one axis preserves explicit periodic
                # images on the other axes without folding them back into [0, 1).
                for edit, coord in zip(
                    self._frac_edits, state.unwrapped_fractional_position, strict=True
                ):
                    with QSignalBlocker(edit):
                        edit.refresh_value(coord, force=force_edits)
        finally:
            self._refreshing_controls = was_refreshing

        # Update active candidate table row metrics & summary label.
        clearance_text = (
            f"{state.clearance_ang:.2f}" if math.isfinite(state.clearance_ang) else NO_VALUE_TEXT
        )
        angle_text = f"{round(angle):.0f}°" if angle is not None else NO_VALUE_TEXT
        distance = distance_to_hop_segment_ang(
            state.cartesian_position_ang,
            candidate.start_fractional,
            candidate.end_fractional,
            self._structure.lattice_vectors,
        )
        row = self._active_candidate_index
        with QSignalBlocker(self._candidates_table):
            set_workflow_table_item(
                self._candidates_table, row, _DISTANCE_COLUMN, f"{distance:.2f}"
            )
            set_workflow_table_item(self._candidates_table, row, _CLEARANCE_COLUMN, clearance_text)
            clearance_item = self._candidates_table.item(row, _CLEARANCE_COLUMN)
            if clearance_item is not None:
                clearance_item.setToolTip(
                    clearance_floor_note(candidate, _state_below_floor(state))
                )
            set_workflow_table_item(self._candidates_table, row, _BEND_COLUMN, angle_text)
            set_workflow_table_item(
                self._candidates_table,
                row,
                0,
                _state_display_name(
                    state, self._catalogue_sites, self._candidates_table.fontMetrics()
                ),
            )
            set_workflow_table_item(
                self._candidates_table, row, 1, candidate_verdict_text(candidate, site=state.site)
            )
            verdict_item = self._candidates_table.item(row, 1)
            if verdict_item is not None:
                verdict_item.setToolTip(
                    candidate_verdict_tooltip(
                        candidate,
                        site=state.site,
                        below_floor=_state_below_floor(state),
                        moved=moved,
                        catalogue=self._catalogue_sites,
                    )
                )

        self._refresh_metrics_label(state)
        self._update_locus_action_states()

        if in_place:
            self._update_viewer_marker_in_place()
        else:
            self._render_full_overlays_for_active_candidate()

        self._refresh_profile_plot(debounce_uep=debounce_uep)
        self.candidate_state_changed.emit(state)

    def _sync_slider_and_edit(
        self,
        *,
        axis: int,
        value: float,
        slider: QSlider,
        edit: DecimalLineEdit,
        force_edit: bool,
    ) -> None:
        low, high = self._slider_bounds[axis]
        if value < low or value > high:
            margin = max(0.25, 0.1 * abs(value))
            low = min(low, value - margin)
            high = max(high, value + margin)
            self._slider_bounds[axis] = (low, high)
            with QSignalBlocker(slider):
                slider.setRange(
                    int(round(low * _SLIDER_RESOLUTION)),
                    int(round(high * _SLIDER_RESOLUTION)),
                )
        with QSignalBlocker(slider):
            slider.setValue(int(round(value * _SLIDER_RESOLUTION)))
        with QSignalBlocker(edit):
            edit.refresh_value(value, force=force_edit)

    # ------------------------------------------------------------------
    # 3D viewer rendering & in-place updates
    # ------------------------------------------------------------------

    def _sync_viewer_structure(self) -> None:
        sig = _structure_signature(self._structure)
        if sig == self._viewer_structure_sig:
            return
        self._viewer_structure_sig = sig
        if self._structure is None:
            with self._viewer.batch_update():
                self._viewer.set_isosurfaces(None)
                self._viewer.set_point_overlays(None)
                self._viewer.set_line_overlays(None)
                self._viewer.set_structure(None)
            return
        with self._viewer.batch_update():
            self._viewer.set_structure(self._structure)
            self._viewer.select_atoms([])

    def _render_hop_without_candidate(self) -> None:
        self._invalidate_uep_profile_requests()
        self._resolve_active_endpoints()
        self._sync_viewer_structure()
        if self._structure is None:
            self._profile_plot.clear_profile()
            return
        if self._active_start_frac is None or self._active_end_frac is None:
            self._profile_plot.clear_profile()
            with self._viewer.batch_update():
                self._viewer.set_isosurfaces(None)
                self._viewer.set_point_overlays(None)
                self._viewer.set_line_overlays(None)
            return
        lattice = lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
        r_start = self._active_start_frac @ lattice
        r_end = self._active_end_frac @ lattice
        colours = structure_overlay_colours()
        with self._viewer.batch_update():
            self._viewer.set_isosurfaces(None)
            self._viewer.set_point_overlays(
                [
                    {
                        "positions": [r_start.tolist(), r_end.tolist()],
                        "colors": [colours.path_start, colours.path_end],
                        "radii": [_ENDPOINT_OVERLAY_RADIUS, _ENDPOINT_OVERLAY_RADIUS],
                        "shape": "sphere",
                        "alpha": 0.94,
                    }
                ]
            )
            self._viewer.set_line_overlays(
                [
                    {
                        "start": r_start.tolist(),
                        "end": r_end.tolist(),
                        "color": colours.path_arrow,
                        "width": _HOP_ARROW_WIDTH,
                        "alpha": 0.92,
                        "arrow": True,
                    }
                ]
            )
        # Render direct clearance profile immediately; sample optional UEP off the GUI thread.
        start_tuple = (
            float(self._active_start_frac[0]),
            float(self._active_start_frac[1]),
            float(self._active_start_frac[2]),
        )
        end_tuple = (
            float(self._active_end_frac[0]),
            float(self._active_end_frac[1]),
            float(self._active_end_frac[2]),
        )
        clearance = hop_clearance_profile(
            self._structure,
            start_tuple,
            end_tuple,
            n_points=_PROFILE_SAMPLE_POINTS,
            preserve_via_image=True,
        )
        self._profile_plot.set_profiles(clearance, uep_profile=None)
        if self._uep_field is not None:
            self._uep_profile_generation += 1
            self._schedule_uep_profile_request(
                _UepProfileRequest(
                    generation=self._uep_profile_generation,
                    structure=self._structure,
                    uep_field=self._uep_field,
                    start_fractional=start_tuple,
                    end_fractional=end_tuple,
                    clearance_profile=clearance,
                ),
                debounce=False,
            )

    def _build_active_point_overlays(self) -> list[dict[str, Any]]:
        assert self._structure is not None and self._active_state is not None
        lattice = lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
        cand = self._active_state.candidate
        r_start = np.asarray(cand.start_fractional, dtype=float) @ lattice
        r_end = np.asarray(cand.end_fractional, dtype=float) @ lattice
        r_ts = list(self._active_state.cartesian_position_ang)
        colours = structure_overlay_colours()
        return [
            {
                "positions": [r_start.tolist(), r_end.tolist()],
                "colors": [colours.path_start, colours.path_end],
                "radii": [_ENDPOINT_OVERLAY_RADIUS, _ENDPOINT_OVERLAY_RADIUS],
                "shape": "sphere",
                "alpha": 0.94,
            },
            {
                "positions": [r_ts],
                "colors": [colours.transition_state_marker],
                "radii": [_SADDLE_OVERLAY_RADIUS],
                "shape": "diamond",
                "alpha": 0.96,
            },
        ]

    def _build_piecewise_hop_arrows(self) -> list[dict[str, Any]]:
        assert self._structure is not None and self._active_state is not None
        lattice = lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
        cand = self._active_state.candidate
        r_start = np.asarray(cand.start_fractional, dtype=float) @ lattice
        r_end = np.asarray(cand.end_fractional, dtype=float) @ lattice
        r_ts = np.asarray(self._active_state.cartesian_position_ang, dtype=float)
        colours = structure_overlay_colours()
        arrows: list[dict[str, Any]] = []
        if float(np.linalg.norm(r_ts - r_start)) > 1e-6:
            arrows.append(
                {
                    "start": r_start.tolist(),
                    "end": r_ts.tolist(),
                    "color": colours.path_arrow,
                    "width": _HOP_ARROW_WIDTH,
                    "alpha": 0.92,
                    "arrow": True,
                }
            )
        if float(np.linalg.norm(r_end - r_ts)) > 1e-6:
            arrows.append(
                {
                    "start": r_ts.tolist(),
                    "end": r_end.tolist(),
                    "color": colours.path_arrow,
                    "width": _HOP_ARROW_WIDTH,
                    "alpha": 0.92,
                    "arrow": True,
                }
            )
        return arrows

    def _render_full_overlays_for_active_candidate(self) -> None:
        if self._structure is None or self._active_state is None:
            return
        cand = self._active_state.candidate
        lattice = lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
        colours = structure_overlay_colours()

        isosurfaces: list[dict[str, Any]] = []
        symmetry_lines: list[dict[str, Any]] = []
        dim = int(cand.locus_dimension)
        anchor = (
            self._active_anchor_cart
            if self._active_anchor_cart is not None
            else np.asarray(cand.cartesian_position_ang, dtype=float)
        )

        if dim == 2 and cand.locus.constraint_normals_cartesian.shape == (1, 3):
            origin = _plane_cell_origin(cand.unwrapped_fractional_position)
            verts, faces, borders = clip_plane_to_cell_mesh(
                self._structure.lattice_vectors,
                anchor_cartesian_ang=anchor,
                normal_cartesian=cand.locus.constraint_normals_cartesian[0],
                cell_origin_fractional=origin,
            )
            if len(verts) == 0 and origin != (0.0, 0.0, 0.0):
                verts, faces, borders = clip_plane_to_cell_mesh(
                    self._structure.lattice_vectors,
                    anchor_fractional=cand.fractional_position,
                    normal_cartesian=cand.locus.constraint_normals_cartesian[0],
                    cell_origin_fractional=(0.0, 0.0, 0.0),
                )
            if len(verts) > 0 and len(faces) > 0:
                isosurfaces.append(
                    {
                        "vertices": verts,
                        "faces": faces,
                        "color": colours.symmetry_plane,
                        "alpha": _PLANE_SURFACE_ALPHA,
                    }
                )
                for seg_start, seg_end in borders:
                    symmetry_lines.append(
                        {
                            "start": list(seg_start),
                            "end": list(seg_end),
                            "color": colours.symmetry_plane,
                            "width": _PLANE_BORDER_WIDTH,
                            "alpha": _PLANE_BORDER_ALPHA,
                            "arrow": False,
                        }
                    )
        elif dim == 1 and cand.locus.basis_cartesian.shape == (1, 3):
            direction = np.asarray(cand.locus.basis_cartesian[0], dtype=float)
            origin = _plane_cell_origin(cand.unwrapped_fractional_position)
            seg_start, seg_end = _clip_line_to_box(
                anchor,
                direction,
                lattice,
                cell_origin_fractional=origin,
            )
            symmetry_lines.append(
                {
                    "start": seg_start.tolist(),
                    "end": seg_end.tolist(),
                    "color": colours.symmetry_axis,
                    "width": _AXIS_LINE_WIDTH,
                    "alpha": 0.9,
                    "arrow": False,
                }
            )

        self._cached_symmetry_lines = symmetry_lines
        point_overlays = self._build_active_point_overlays()
        line_overlays = [*self._build_piecewise_hop_arrows(), *symmetry_lines]

        with self._viewer.batch_update():
            self._viewer.set_isosurfaces(isosurfaces or None)
            self._viewer.set_point_overlays(point_overlays)
            self._viewer.set_line_overlays(line_overlays)

    def _update_viewer_marker_in_place(self) -> None:
        """Translate the diamond marker in place and refresh hop arrows without rebuilding atoms."""

        if self._structure is None or self._active_state is None:
            return
        point_overlays = self._build_active_point_overlays()
        line_overlays = [*self._build_piecewise_hop_arrows(), *self._cached_symmetry_lines]
        with self._viewer.batch_update():
            self._viewer.set_point_overlays(point_overlays)
            self._viewer.set_line_overlays(line_overlays)

    def _refresh_profile_plot(self, *, debounce_uep: bool = False) -> None:
        self._invalidate_uep_profile_requests()
        if self._structure is None or self._active_state is None:
            self._profile_plot.clear_profile()
            return
        state = self._active_state
        cand = state.candidate
        lattice = lattice_matrix(self._structure.lattice_vectors, error=EnergyBarrierError)
        r_start = np.asarray(cand.start_fractional, dtype=float) @ lattice
        r_end = np.asarray(cand.end_fractional, dtype=float) @ lattice
        r_ts = np.asarray(state.cartesian_position_ang, dtype=float)
        len_1 = float(np.linalg.norm(r_ts - r_start))
        len_2 = float(np.linalg.norm(r_end - r_ts))
        total_len = len_1 + len_2
        s_ts = (len_1 / total_len) if total_len > 1e-12 else 0.5

        clearance = hop_clearance_profile(
            self._structure,
            cand.start_fractional,
            cand.end_fractional,
            via_fractional=state.unwrapped_fractional_position,
            n_points=_PROFILE_SAMPLE_POINTS,
            preserve_via_image=True,
        )
        # Update clearance curve immediately on the GUI thread.
        self._profile_plot.set_profiles(
            clearance,
            uep_profile=None,
            ts_reaction_coord=s_ts,
            ts_clearance_ang=state.clearance_ang,
            ts_uep_mev=None,
        )
        if self._uep_field is not None and self._active_anchor_cart is not None:
            self._uep_profile_generation += 1
            anchor_tuple = (
                float(self._active_anchor_cart[0]),
                float(self._active_anchor_cart[1]),
                float(self._active_anchor_cart[2]),
            )
            self._schedule_uep_profile_request(
                _UepProfileRequest(
                    generation=self._uep_profile_generation,
                    structure=self._structure,
                    uep_field=self._uep_field,
                    start_fractional=cand.start_fractional,
                    end_fractional=cand.end_fractional,
                    clearance_profile=clearance,
                    via_fractional=state.unwrapped_fractional_position,
                    s_ts=s_ts,
                    ts_clearance_ang=state.clearance_ang,
                    candidate=cand,
                    coords_ang=state.locus_coordinates_ang,
                    anchor_cartesian=anchor_tuple,
                    precomputed_uep_ev=state.uep_potential_ev,
                    uep_cache_key=self._uep_cache_key_for(state.unwrapped_fractional_position),
                ),
                debounce=debounce_uep,
            )

    # ------------------------------------------------------------------
    # Saved transition states panel & actions
    # ------------------------------------------------------------------

    def _apply_saved_row_styling(self, row_index: int, row: SavedTransitionStateRow) -> None:
        relax_item = self._saved_table.item(row_index, 2)
        if relax_item is not None:
            lowered = row.relaxation.strip().lower()
            if lowered.startswith("relaxed"):
                relax_item.setForeground(status_brush("completed"))
            elif lowered in ("running", "queued", "submitting", "failed", "stopped", "cancelled"):
                relax_item.setForeground(status_brush(lowered))
            else:
                relax_item.setForeground(QBrush(QColor(current_palette().text_muted)))

        hessian_item = self._saved_table.item(row_index, 5)
        if hessian_item is not None:
            palette = current_palette()
            if row.effective_hessian_is_warning:
                hessian_item.setForeground(QBrush(QColor(palette.warning)))
            elif row.hessian_verdict_kind == HessianVerdictKind.FIRST_ORDER_SADDLE.value:
                hessian_item.setForeground(QBrush(QColor(palette.success)))
            else:
                hessian_item.setForeground(QBrush(QColor(palette.text_primary)))

    def _selected_saved_row(self) -> SavedTransitionStateRow | None:
        rows = sorted({index.row() for index in self._saved_table.selectedIndexes()})
        if not rows:
            return None
        row_index = rows[0]
        if 0 <= row_index < len(self._saved_rows):
            return self._saved_rows[row_index]
        return None

    def _update_saved_action_states(self) -> None:
        row = self._selected_saved_row()
        if row is None:
            self._stage_relaxation_button.setEnabled(False)
            self._stage_relaxation_button.setToolTip(
                "Select a saved transition state to stage a constrained relaxation."
            )
            self._hessian_button.setEnabled(False)
            self._hessian_button.setToolTip(
                "Select a saved transition state to run a muon-only Hessian."
            )
            self._open_modes_button.setEnabled(False)
            self._open_modes_button.setToolTip(
                "Select a saved transition state with a completed Hessian to open its modes."
            )
            self._mark_stopping_site_button.setEnabled(False)
            self._mark_stopping_site_button.setToolTip(
                "Select a relaxed transition state to mark it as a stopping site."
            )
            self._nudge_off_ridge_button.setEnabled(False)
            self._nudge_off_ridge_button.setToolTip(
                "Select a transition state with 2 or more unstable modes to nudge off the ridge."
            )
            self._remove_ts_button.setEnabled(False)
            self._remove_ts_button.setToolTip("Select a saved transition state to remove it.")
            return

        # Stage relaxation
        can_stage = row.effective_can_stage_relaxation
        self._stage_relaxation_button.setEnabled(can_stage)
        self._stage_relaxation_button.setToolTip(
            "Stage this transition state in Muon Sites > Relaxations without leaving this window."
            if can_stage
            else row.stage_unavailable_reason
            or "This transition state already has a completed relaxation."
        )

        # Run muon Hessian…
        self._hessian_button.setEnabled(True)
        self._hessian_button.setToolTip(
            "Run a muon-only Hessian on this relaxed transition state to classify its modes."
            if row.is_relaxed
            else "Run a muon-only Hessian at this converged NEB peak to classify its modes."
            if row.is_converged_neb_peak
            else "Run a muon-only Hessian pre-screen on this unrelaxed transition state."
        )

        # Open modes
        self._open_modes_button.setEnabled(row.has_completed_hessian)
        self._open_modes_button.setToolTip(
            "Open the phonon mode analysis for this transition state."
            if row.has_completed_hessian
            else "Run a muon-only or full-cell Hessian before opening modes."
        )

        # Mark as stopping site
        can_mark = row.effective_can_mark_as_stopping_site and not row.held_reason
        self._mark_stopping_site_button.setEnabled(can_mark)
        if row.held_reason:
            self._mark_stopping_site_button.setToolTip(row.held_reason)
        elif not can_mark:
            if not row.is_relaxed:
                self._mark_stopping_site_button.setToolTip(
                    "Relax this transition state before marking it as a stopping site."
                )
            elif row.hessian_verdict_kind == HessianVerdictKind.FIRST_ORDER_SADDLE.value:
                self._mark_stopping_site_button.setToolTip(
                    "Its Hessian finds 1 unstable mode: it cannot be marked as a stopping site."
                )
            elif row.hessian_verdict_kind == HessianVerdictKind.HIGHER_ORDER_SADDLE.value:
                self._mark_stopping_site_button.setToolTip(
                    "Its Hessian finds 2 or more unstable modes: nudge off the ridge instead of "
                    "marking it."
                )
            else:
                self._mark_stopping_site_button.setToolTip(
                    "This transition state cannot be marked as a stopping site."
                )
        elif row.hessian_verdict_kind == HessianVerdictKind.LOCAL_MINIMUM.value:
            self._mark_stopping_site_button.setToolTip(
                "Its Hessian finds no unstable mode; reclassify it as a stopping site."
            )
        else:
            self._mark_stopping_site_button.setToolTip(
                "Reclassify this relaxed transition state as a stopping site."
            )

        # Nudge off ridge…
        can_nudge = row.effective_can_nudge_off_ridge
        self._nudge_off_ridge_button.setEnabled(can_nudge)
        self._nudge_off_ridge_button.setToolTip(
            "Displace this transition state along a transverse imaginary mode to step off the "
            "ridge."
            if can_nudge
            else NUDGE_UNAVAILABLE_TOOLTIP
        )

        # Remove
        self._remove_ts_button.setEnabled(not row.held_reason)
        self._remove_ts_button.setToolTip(
            row.held_reason or f"Remove saved transition state '{row.label}' from the project."
        )

    def _emit_stage_relaxation(self) -> None:
        row = self._selected_saved_row()
        if row is not None and row.effective_can_stage_relaxation:
            self.stage_relaxation_requested.emit(row.site_id)

    def _emit_run_hessian(self) -> None:
        row = self._selected_saved_row()
        if row is not None:
            self.run_muon_hessian_requested.emit(row.site_id)

    def _emit_open_modes(self) -> None:
        row = self._selected_saved_row()
        if row is not None and row.has_completed_hessian:
            self.open_modes_requested.emit(row.site_id)

    def _emit_mark_as_stopping_site(self) -> None:
        row = self._selected_saved_row()
        if row is not None and row.effective_can_mark_as_stopping_site and not row.held_reason:
            self.mark_as_stopping_site_requested.emit(row.site_id)

    def _emit_nudge_off_ridge(self) -> None:
        row = self._selected_saved_row()
        if row is not None and row.effective_can_nudge_off_ridge:
            self.nudge_off_ridge_requested.emit(row.site_id)

    def _on_remove_selected_transition_state(self) -> None:
        row = self._selected_saved_row()
        # Delete and Backspace reach here even while a running NEB job holds the row.
        if row is None or row.held_reason:
            return
        if not workflow_table_utils.confirm_destructive(
            self,
            "Remove transition state",
            f"Remove transition state '{row.label}'?",
            "This removes the saved transition state from the project.",
            accept_label="Remove",
            reject_label="Cancel",
        ):
            return
        self.remove_transition_state_requested.emit(row.site_id)


__all__ = [
    "RECLASSIFY_SITE_TEXT",
    "ExplorerCandidateState",
    "ReclassifySiteOffer",
    "ExplorerHopOption",
    "SavedTransitionStateRow",
    "TransitionStateExplorerWidget",
    "TransitionStateSavePayload",
    "reclassify_site_offer",
]
