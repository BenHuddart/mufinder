"""Dialog for remote cluster submission runtime settings."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
import re

from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStyle,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
    QComboBox,
)

from PySide6.QtCore import Qt, QTimer
from shiboken6 import isValid
from PySide6.QtGui import QGuiApplication, QKeyEvent, QMoveEvent, QResizeEvent, QShowEvent

from mufinder.app import workflow_table_utils
from mufinder.app.cluster_ui_utils import resolve_cluster_credentials
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.farm_validation import check_farm_counts
from mufinder.app.screen_utils import available_screen_area, clamp_to_screen
from mufinder.app.theme import (
    controls_scroll_area,
    scaled_to_text,
    style_error_text,
    style_hint_text,
    style_inline_group,
    style_warning_text,
)
from mufinder.domain.cluster import (
    ADDQUEUE_MEMORY_FIELD,
    PLACEHOLDER_USERNAME,
    SLURM_MEMORY_FIELD,
    ClusterConfig,
    ClusterSubmissionConfig,
)
from mufinder.domain.text import plural
from mufinder.services.cluster_queues import (
    ProcessPlacement,
    capacity_issue,
    equal_placements,
    is_valid_queue_name,
    max_memory_per_process_gb,
    memory_issue,
    placement_issue,
    walltime_issue,
)
from mufinder.services.keychain import credential_store_for_display, uses_stored_passwords
from mufinder.services.kpoint_parallelism import (
    InitialKpoints,
    JobKpoints,
    balanced_process_counts,
    core_split_text,
    is_balanced,
)
from mufinder.services.cluster_security import same_credential_target
from mufinder.services.cluster_submission_planner import can_reuse_cluster_connection
from mufinder.services.script_template import (
    SubmissionTemplateNotes,
    mem_per_cpu_request_gb,
    submission_template_notes,
    template_sends_memory_request,
)
from mufinder.services.ssh_client import SSHCredentials


#: Pre-filled per-CPU memory request, used when a SLURM cluster profile does not
#: define its own default. Chosen to clear the ~5.1 GB peak RSS observed for
#: muon-relaxation CASTEP tasks, which exceeds the ~3.9 GB/task SCARF default.
_DEFAULT_MEM_PER_CPU_GB = 6.0


#: The placement combo entry that leaves placement to the scheduler.
_SCHEDULER_PLACEMENT_TEXT = "Scheduler decides"

#: The dialog's narrowest width at the designed text size, wide enough that most
#: hints stay on one line; a hint that still wraps there keeps the height its
#: lines need (``_fit_hint_heights``).
_MINIMUM_WIDTH = 480

#: The height the dialog opens at when its form needs no more.
_INITIAL_HEIGHT = 480


class _MinimumSizeLayout(QVBoxLayout):
    """A layout the scroll area sizes by its minimum, not by height for width.

    The form's wrapped hints carry the heights their lines need
    (``_fit_hint_heights``), so its minimum size is the size it is shown at;
    a scroll area asked for height for width would add the fields' preferred
    heights and scroll a form that fits.
    """

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt override
        return False


#: The least height the form's scroll area keeps on a short screen, so a few of
#: its rows still show.
_MINIMUM_SCROLL_HEIGHT = 160


class ClusterSubmissionDialog(QDialog):
    """Collect runtime options for remote cluster execution."""

    def __init__(
        self,
        *,
        job_labels: list[str],
        charge_summary: str = "",
        cluster_configs: list[ClusterConfig],
        default_cluster_name: str | None = None,
        initial_config: ClusterSubmissionConfig | None = None,
        project_name: str = "",
        workflow_type: str = "",
        connected_cluster_name: str | None = None,
        connected_username: str | None = None,
        connected_config: ClusterConfig | None = None,
        farm_counts: Mapping[str, int] | None = None,
        kpoint_counts: Mapping[str, InitialKpoints]
        | Iterable[tuple[str, InitialKpoints]]
        | None = None,
        edit_cluster: Callable[[QWidget, str], list[ClusterConfig]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self._job_labels = list(job_labels)
        # Per-job CASTEP task-farm counts, keyed by job label; validated against
        # the requested rank count (see mufinder.app.farm_validation).
        self._farm_counts = {str(label): int(count) for label, count in (farm_counts or {}).items()}
        # Each job's label and initial-SCF k-points, one entry per job (two jobs
        # may share a label): the source of the balanced core counts offered
        # under the core count. A job's farms are looked up by its label.
        entries = (
            kpoint_counts.items() if isinstance(kpoint_counts, Mapping) else kpoint_counts or ()
        )
        self._kpoint_counts = [(str(label), kpoints) for label, kpoints in entries]
        self._cluster_configs = {config.name: config for config in cluster_configs}
        self._project_name = self._sanitize_path_component(project_name)
        self._workflow_type = self._sanitize_path_fragment(workflow_type)
        self._initial_config = initial_config
        self._connected_cluster_name = (connected_cluster_name or "").strip().casefold()
        self._connected_username = (connected_username or "").strip()
        self._connected_config = connected_config
        self._resolved_credentials: SSHCredentials | None = None
        # Opens a cluster's profile and returns the clusters as saved afterwards.
        self._edit_cluster = edit_cluster
        # The directory the profile gave, so a username typed later can follow it.
        self._automatic_working_directory = ""
        # Whether a refit to the screen waits for the next events.
        self._fit_pending = False
        # Whether the form is too tall for the screen and scrolls.
        self._form_scrolls = False
        # The block last scrolled into view, shown again once the dialog settles.
        self._revealed_block: QLabel | None = None
        self._watching_screen = False
        self._refitting = False
        # The frame height the last fit allowed for, and whether a refit for a
        # newly reported frame is waiting (_refit_when_framed).
        self._fitted_frame = 0
        self._refit_queued = False

        self.setWindowTitle("Run calculations on a remote cluster")
        self.resize(620, _INITIAL_HEIGHT)

        layout = QVBoxLayout(self)

        summary = self._job_summary_text()
        if charge_summary:
            summary = (
                f"You are about to submit {charge_summary}."
                if len(job_labels) == 1
                else f"{summary}\n{charge_summary}"
            )
        self._summary_label = QLabel(summary)
        self._summary_label.setTextFormat(
            Qt.TextFormat.RichText
            if charge_summary and len(job_labels) == 1
            else Qt.TextFormat.PlainText
        )
        self._summary_label.setWordWrap(True)
        layout.addWidget(self._summary_label)

        form_group = QGroupBox("Submission settings", self)
        form = QFormLayout(form_group)
        self._form = form

        cluster_row = QWidget(form_group)
        style_inline_group(cluster_row)
        cluster_layout = QHBoxLayout(cluster_row)
        cluster_layout.setContentsMargins(0, 0, 0, 0)
        self._cluster_combo = QComboBox(cluster_row)
        self._cluster_combo.setAccessibleName("Remote cluster")
        for config in cluster_configs:
            self._cluster_combo.addItem(config.name)
        cluster_layout.addWidget(self._cluster_combo, 1)
        # Opens the chosen cluster's profile, where the limits a block names
        # (node list, node memory, queue maximum walltime) are kept.
        self._edit_cluster_button = QPushButton("Edit cluster…", cluster_row)
        self._edit_cluster_button.setToolTip("Open this cluster's profile in Setup > HPC clusters.")
        self._edit_cluster_button.setAutoDefault(False)
        self._edit_cluster_button.setVisible(edit_cluster is not None)
        cluster_layout.addWidget(self._edit_cluster_button)
        form.addRow("Remote cluster", cluster_row)

        # Editable, so a queue the profile does not list can still be typed.
        # Picking a listed queue applies its defaults; typing does not.
        self._queue_name_label = QLabel("Queue or partition", form_group)
        self._queue_combo = QComboBox(form_group)
        self._queue_combo.setEditable(True)
        self._queue_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._queue_combo.lineEdit().setPlaceholderText("Scheduler default")
        form.addRow(self._queue_name_label, self._queue_combo)
        # Blocks and warnings sit on their own line under the field they are
        # about; a block also disables OK (``_refresh_blocks``).
        self._queue_issue = self._issue_label("Queue problem", form_group)
        form.addRow("", self._queue_issue)
        self._queue_warning = self._warning_label("Queue warning", form_group)
        form.addRow("", self._queue_warning)
        self._queue_hint = QLabel(form_group)
        self._queue_hint.setWordWrap(True)
        self._queue_hint.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        style_hint_text(self._queue_hint)
        form.addRow("", self._queue_hint)

        self._working_directory_edit = QLineEdit(form_group)
        form.addRow("Remote working directory", self._working_directory_edit)

        self._username_edit = QLineEdit(form_group)
        form.addRow("Username", self._username_edit)

        self._num_processes_spin = QSpinBox(form_group)
        self._num_processes_spin.setRange(1, 4096)
        self._num_processes_spin.setValue(1)
        form.addRow("Processor cores per job", self._num_processes_spin)
        self._cores_issue = self._issue_label("Processor cores problem", form_group)
        form.addRow("", self._cores_issue)
        self._farm_warning = self._warning_label("Task farm warning", form_group)
        form.addRow("", self._farm_warning)

        # The k-points of the jobs' initial SCF and the core counts that share
        # them evenly; a hint only, never a block.
        self._kpoint_hint = QLabel(form_group)
        self._kpoint_hint.setWordWrap(True)
        self._kpoint_hint.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._kpoint_hint.setAccessibleName("Initial SCF k-points")
        style_hint_text(self._kpoint_hint)
        form.addRow("", self._kpoint_hint)
        self._balanced_label = QLabel("Balanced choices", form_group)
        self._balanced_combo = QComboBox(form_group)
        self._balanced_combo.setAccessibleName("Balanced choices")
        self._balanced_combo.setPlaceholderText("Choose a balanced count")
        form.addRow(self._balanced_label, self._balanced_combo)
        self._balance_note = QLabel(form_group)
        self._balance_note.setWordWrap(True)
        self._balance_note.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._balance_note.setAccessibleName("Processor core balance")
        style_hint_text(self._balance_note)
        form.addRow("", self._balance_note)
        self._build_kpoint_rows()

        # addqueue only: the equal splits of the total that the profile's nodes
        # can hold, rebuilt whenever the total or the cluster changes.
        self._placement_label = QLabel("Node placement", form_group)
        self._placement_combo = QComboBox(form_group)
        self._placement_combo.setAccessibleName("Node placement")
        form.addRow(self._placement_label, self._placement_combo)
        self._placement_issue_label = self._issue_label("Node placement problem", form_group)
        form.addRow("", self._placement_issue_label)
        self._placement_hint = QLabel(form_group)
        self._placement_hint.setWordWrap(True)
        self._placement_hint.setAccessibleName("Node placement request")
        style_hint_text(self._placement_hint)
        form.addRow("", self._placement_hint)

        self._walltime_edit = QLineEdit(form_group)
        self._walltime_edit.setPlaceholderText("HH:MM:SS")
        form.addRow("Maximum runtime", self._walltime_edit)
        self._walltime_issue = self._issue_label("Maximum runtime problem", form_group)
        form.addRow("", self._walltime_issue)

        self._memory_label = QLabel(ADDQUEUE_MEMORY_FIELD, form_group)
        self._memory_spin = DecimalLineEdit(form_group)
        self._memory_spin.setRange(0.1, 2048.0)
        self._memory_spin.setDecimals(2)
        self._memory_spin.setSingleStep(0.5)
        self._memory_spin.setValue(7.5)
        form.addRow(self._memory_label, self._memory_spin)

        # SLURM path: the checkbox doubles as the row label so "off" (no
        # #SBATCH memory directive, scheduler default applies) stays distinct
        # from "0 GB", which the value field cannot express.
        self._mem_per_cpu_check = QCheckBox(SLURM_MEMORY_FIELD, form_group)
        self._mem_per_cpu_edit = DecimalLineEdit(form_group)
        self._mem_per_cpu_edit.setRange(0.1, 2048.0)
        self._mem_per_cpu_edit.setDecimals(2)
        self._mem_per_cpu_edit.setSingleStep(0.5)
        self._mem_per_cpu_edit.setValue(_DEFAULT_MEM_PER_CPU_GB)
        self._mem_per_cpu_edit.setToolTip(
            "Requested memory per allocated CPU, emitted as #SBATCH --mem-per-cpu. "
            "Raise this when jobs are killed by the cluster's out-of-memory handler."
        )
        form.addRow(self._mem_per_cpu_check, self._mem_per_cpu_edit)
        self._memory_warning = self._warning_label("Memory per CPU warning", form_group)
        form.addRow("", self._memory_warning)
        self._memory_issue = self._issue_label("Memory problem", form_group)
        form.addRow("", self._memory_issue)
        # The most memory per process the layout fits, from the profile's node memory.
        self._memory_hint = QLabel(form_group)
        self._memory_hint.setWordWrap(True)
        self._memory_hint.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._memory_hint.setAccessibleName("Memory limit")
        style_hint_text(self._memory_hint)
        form.addRow("", self._memory_hint)

        self._comment_label = QLabel("Submission note", form_group)
        self._comment_edit = QLineEdit(form_group)
        self._comment_edit.setPlaceholderText("Optional note for this submission")
        form.addRow(self._comment_label, self._comment_edit)

        self._target_secret_label = QLabel("Cluster password or key passphrase", form_group)
        self._target_secret_edit = QLineEdit(form_group)
        self._target_secret_edit.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow(self._target_secret_label, self._target_secret_edit)
        # The template notes the queue and memory fields carry (``_refresh_queue_hint``).
        self._template_notes = SubmissionTemplateNotes()
        # What the core count's accessible description says about k-points.
        self._kpoint_description = ""
        self._password_label = self._target_secret_label
        self._password_edit = self._target_secret_edit

        self._jump_secret_label = QLabel("Jump host password or key passphrase", form_group)
        self._jump_secret_edit = QLineEdit(form_group)
        self._jump_secret_edit.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow(self._jump_secret_label, self._jump_secret_edit)

        self._auth_hint = QLabel(form_group)
        self._auth_hint.setWordWrap(True)
        # Keep the hint top-aligned with explicit headroom to avoid glyph clipping.
        self._auth_hint.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self._auth_hint.setContentsMargins(0, 0, 0, 0)
        self._auth_hint.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._auth_hint.setMinimumHeight(self._auth_hint.fontMetrics().lineSpacing() + 6)
        # Add the label as a full-row widget so it isn't cramped by the form's label column
        form.addRow(self._auth_hint)

        # The form scrolls when the screen is too short for it, so OK and
        # Cancel below it always stay on screen (see _fit_to_screen).
        self._scroll = controls_scroll_area(self)
        self._scroll.setAccessibleName("Submission settings")
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Spare height is shared out as it was with the group box in its place.
        self._scroll.setSizePolicy(form_group.sizePolicy())
        content = QWidget(self._scroll)
        content_layout = _MinimumSizeLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addWidget(form_group)
        self._scroll.setWidget(content)
        layout.addWidget(self._scroll)

        self._button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        submit_button = self._button_box.button(QDialogButtonBox.StandardButton.Ok)
        if submit_button is not None:
            submit_button.setText(f"Submit {plural(len(self._job_labels), 'job')}")
        layout.addWidget(self._button_box)

        self._button_box.accepted.connect(self._accept_if_valid)
        self._button_box.rejected.connect(self.reject)
        self._cluster_combo.currentTextChanged.connect(lambda *_: self._apply_cluster_defaults())
        self._queue_combo.activated.connect(lambda *_: self._on_queue_activated())
        self._queue_combo.editTextChanged.connect(lambda *_: self._refresh_queue_hint())
        self._walltime_edit.textChanged.connect(lambda *_: self._refresh_blocks())
        self._memory_spin.valueChanged.connect(lambda *_: self._refresh_blocks())
        self._mem_per_cpu_edit.valueChanged.connect(lambda *_: self._refresh_blocks())
        self._edit_cluster_button.clicked.connect(self._open_cluster_profile)
        self._username_edit.textChanged.connect(lambda *_: self._on_username_changed())
        self._mem_per_cpu_check.toggled.connect(self._mem_per_cpu_edit.setEnabled)
        self._mem_per_cpu_check.toggled.connect(lambda *_: self._refresh_queue_hint())
        self._mem_per_cpu_check.toggled.connect(lambda *_: self._refresh_blocks())
        self._mem_per_cpu_edit.setEnabled(self._mem_per_cpu_check.isChecked())
        self._num_processes_spin.valueChanged.connect(lambda *_: self._on_total_changed())
        self._placement_combo.currentIndexChanged.connect(lambda *_: self._refresh_placement())
        self._balanced_combo.currentIndexChanged.connect(self._on_balanced_choice)

        if default_cluster_name:
            index = self._cluster_combo.findText(default_cluster_name)
            if index >= 0:
                self._cluster_combo.setCurrentIndex(index)
        elif self._initial_config is not None and self._initial_config.cluster_name:
            index = self._cluster_combo.findText(self._initial_config.cluster_name)
            if index >= 0:
                self._cluster_combo.setCurrentIndex(index)

        self._apply_cluster_defaults()
        self._apply_initial_config(default_cluster_name=default_cluster_name)
        self._refresh_blocks()
        self._refresh_kpoint_balance()

    def _profile_pointer(self) -> str:
        """Where to correct a profile value that a block relies on."""

        if self._edit_cluster is not None:
            return "Use Edit cluster… if the cluster profile is out of date."
        return "Correct the cluster profile in Setup > HPC clusters if it is out of date."

    def _with_pointer(self, issue: str) -> str:
        return f"{issue} {self._profile_pointer()}"

    def _blocks(self) -> dict[QLabel, str]:
        """Each field's block: why the request is certain to fail or be refused.

        A block that relies on the cluster profile's figures (its node list,
        node memory or queue maximum walltime) says so and where to correct
        them. The checks themselves are in ``mufinder.services.cluster_queues``
        and ``mufinder.app.farm_validation``.
        """

        config = self.selected_cluster_config()
        node_groups = self._node_groups()
        total = self._num_processes_spin.value()
        per_node = self.selected_processes_per_node()
        queue_name = self.selected_queue_name()
        blocks: dict[QLabel, str] = {}

        if queue_name and not is_valid_queue_name(queue_name):
            blocks[self._queue_issue] = (
                f"'{queue_name}' is not a queue name. Use letters, digits, '.', '_' and '-', "
                "with commas between several partitions."
            )

        farms = check_farm_counts(self._farm_counts, ranks=total, rank_label="processor cores")
        cores = [farms.blocking_message]
        if per_node is None and capacity_issue(total, node_groups):
            cores.append(self._with_pointer(capacity_issue(total, node_groups)))
        if any(cores):
            blocks[self._cores_issue] = " ".join(text for text in cores if text)

        if per_node is not None:
            issue = placement_issue(total, per_node, node_groups)
            if issue:
                # The arithmetic alone is the user's; a hardware limit is the profile's.
                blocks[self._placement_issue_label] = (
                    issue if placement_issue(total, per_node) else self._with_pointer(issue)
                )

        walltime = self._walltime_edit.text().strip()
        issue = walltime_issue(walltime)
        if not issue and config is not None:
            issue = walltime_issue(
                walltime,
                max_walltime=config.max_walltime_for_queue(queue_name),
                queue_name=queue_name,
            )
            issue = self._with_pointer(issue) if issue else ""
        if issue:
            blocks[self._walltime_issue] = issue

        issue = memory_issue(total, per_node, self._memory_per_process_gb(), node_groups)
        if issue:
            blocks[self._memory_issue] = self._with_pointer(issue)
        return blocks

    def _node_groups(self) -> tuple:
        """The profile's nodes, where they describe the queue the request goes to.

        The node list is the default queue's (see the setup dialog's Nodes
        tab). Another queue may have other nodes, so nothing is known about
        them and nothing is checked.
        """

        config = self.selected_cluster_config()
        if config is None:
            return ()
        queue_name = self.selected_queue_name()
        if queue_name and queue_name != config.default_queue_name.strip():
            return ()
        if self._template_notes.queue:
            # The template names a partition of its own, which may have other nodes.
            return ()
        return config.node_groups

    def _memory_per_process_gb(self) -> float | None:
        """The memory each process is sent with, or ``None`` when none is sent.

        On SLURM that is the request as the job script writes it, and none
        when the template does not use the request.
        """

        if self._is_addqueue_cluster():
            return float(self._memory_spin.value())
        config = self.selected_cluster_config()
        if config is None or not template_sends_memory_request(
            config, queue_name=self.selected_queue_name()
        ):
            return None
        return mem_per_cpu_request_gb(self._selected_mem_per_cpu_gb())

    def _refresh_blocks(self) -> None:
        """Show each block under its field, and enable OK only when there is none.

        The uneven-farm warning and the memory limit hint are refreshed here
        too, since they follow the same fields.
        """

        blocks = self._blocks()
        appeared = []
        for label in (
            self._queue_issue,
            self._cores_issue,
            self._placement_issue_label,
            self._walltime_issue,
            self._memory_issue,
        ):
            text = blocks.get(label, "")
            if text and label.text() != text:
                appeared.append(label)
            label.setText(text)
            self._form.setRowVisible(label, bool(text))
        verdict = check_farm_counts(
            self._farm_counts,
            ranks=self._num_processes_spin.value(),
            rank_label="processor cores",
        )
        self._farm_warning.setText(verdict.warning_message)
        self._form.setRowVisible(self._farm_warning, bool(verdict.warning_message))
        self._refresh_memory_hint()
        self._placement_hint.setText(self._placement_request_text())
        self._form.setRowVisible(
            self._placement_hint,
            self._is_addqueue_cluster() and self._placement_issue_label not in blocks,
        )
        # A field carries its own block and warning for a screen reader.
        notes = self._template_notes
        queue_text = " ".join(t for t in (blocks.get(self._queue_issue, ""), notes.queue) if t)
        self._queue_combo.setAccessibleDescription(queue_text)
        # The editable combo's text field is what takes focus.
        self._queue_combo.lineEdit().setAccessibleDescription(queue_text)
        self._walltime_edit.setAccessibleDescription(blocks.get(self._walltime_issue, ""))
        self._placement_combo.setAccessibleDescription(blocks.get(self._placement_issue_label, ""))
        memory_text = " ".join(
            t
            for t in (blocks.get(self._memory_issue, ""), notes.memory, self._memory_hint.text())
            if t
        )
        for field in (self._memory_spin, self._mem_per_cpu_check, self._mem_per_cpu_edit):
            field.setAccessibleDescription(memory_text)
        self._describe_core_count()
        ok_button = self._button_box.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setEnabled(not blocks)
        self._fit_hint_heights()
        if appeared:
            # A new reason OK is disabled is never left scrolled out of sight.
            self._revealed_block = appeared[-1]
            QTimer.singleShot(0, lambda: self._show_block(appeared[-1]))

    def _show_block(self, label: QLabel) -> None:
        """Scroll the form so ``label`` is in view, unless the dialog has gone."""

        if not isValid(label) or label.isHidden():
            return
        self._scroll.widget().layout().activate()
        # The field being edited is kept in view where both fit; where they do
        # not, the block wins, so OK is never disabled for a reason out of sight.
        focused = QApplication.focusWidget()
        if focused is not None and self._scroll.widget().isAncestorOf(focused):
            self._scroll.ensureWidgetVisible(focused, 0, 0)
        self._scroll.ensureWidgetVisible(label, 0, 0)

    def _refresh_memory_hint(self) -> None:
        """Say how much memory per process the profile's nodes fit for this layout."""

        per_node = self.selected_processes_per_node()
        node_groups = self._node_groups()
        total = self._num_processes_spin.value()
        limit = max_memory_per_process_gb(total, per_node, node_groups)
        if limit is not None and not self._is_addqueue_cluster():
            # SLURM is sent whole megabytes, so step down until the figure as
            # sent still fits.
            while limit > 0.01 and memory_issue(
                total, per_node, mem_per_cpu_request_gb(limit), node_groups
            ):
                limit = round(limit - 0.01, 2)
        text = ""
        if limit is not None:
            # Without a placement the figure assumes the scheduler is free to
            # spread the processes; a template fixing processes per node may not be.
            where = (
                f" at {per_node} per node"
                if per_node is not None
                else " if the scheduler spreads the processes over them"
            )
            text = f"Up to {limit:g} GB per process fits the cluster profile's nodes{where}."
        self._memory_hint.setText(text)
        self._form.setRowVisible(self._memory_hint, bool(text))

    def _placement_request_text(self) -> str:
        """The ``-n`` value the placement sends, or ``""`` when it cannot be sent."""

        total = self._num_processes_spin.value()
        per_node = self.selected_processes_per_node()
        if per_node is None:
            return f"Requests -n {total}"
        try:
            return f"Requests -n {ProcessPlacement.split(total, per_node).addqueue_argument()}"
        except ValueError:
            return ""

    def _open_cluster_profile(self) -> None:
        """Open the chosen cluster's profile and show it as saved afterwards."""

        name = self.selected_cluster_name()
        if self._edit_cluster is None or not name:
            return
        self._reload_clusters(self._edit_cluster(self, name))

    def _on_total_changed(self) -> None:
        self._rebuild_placement_options(self.selected_processes_per_node())
        self._refresh_blocks()
        self._refresh_kpoint_balance()

    def _job_farms(self) -> list[int]:
        """Each job's task-farm count, in the order of its k-points; 1 without farming."""

        return [max(1, self._farm_counts.get(label, 1)) for label, _ in self._kpoint_counts]

    def _known_kpoint_jobs(self) -> list[JobKpoints]:
        """The jobs with a k-point count, each with its farm count."""

        return [
            JobKpoints(kpoints=int(kpoints.count), farms=farms)
            for (_label, kpoints), farms in zip(self._kpoint_counts, self._job_farms())
            if kpoints.count is not None
        ]

    def _build_kpoint_rows(self) -> None:
        """Fill the k-point hint and the balanced choices; both are fixed while the dialog is open."""

        farms = self._job_farms()
        known = self._known_kpoint_jobs()
        choices = (
            balanced_process_counts(
                known,
                maximum=self._num_processes_spin.maximum(),
                farms=self._farm_counts.values(),
            )
            if self._kpoint_counts
            else ()
        )
        hint = " ".join(
            text for text in (self._kpoint_hint_text(), self._farm_hint_text(farms)) if text
        )
        if choices and not known:
            hint += " The balanced choices consider only the farms."
        self._kpoint_hint.setText(hint)
        details = self._job_details(farms)
        self._kpoint_hint.setToolTip("\n".join(details))
        # The tooltip cannot be reached from the keyboard, so the same details
        # are the hint's accessible description and go with the core count's.
        self._kpoint_details = " ".join(f"{detail}." for detail in details)
        self._kpoint_hint.setAccessibleDescription(self._kpoint_details)
        self._form.setRowVisible(self._kpoint_hint, bool(self._kpoint_counts))
        # A choice says how it divides only where that holds for every job.
        shared_farms = farms[0] if len(set(farms)) == 1 else None
        counts = {kpoints.count for _, kpoints in self._kpoint_counts}
        shared_kpoints = next(iter(counts)) if len(counts) == 1 else None
        self._balanced_combo.clear()
        for total in choices:
            split = core_split_text(total, farms=shared_farms, kpoints=shared_kpoints)
            self._balanced_combo.addItem(f"{total}: {split}" if split else str(total), total)
        self._balanced_combo.setCurrentIndex(-1)
        self._form.setRowVisible(self._balanced_combo, bool(choices))

    def _job_details(self, farms: list[int]) -> list[str]:
        """What the hint cannot say of each job.

        That is why a job has no k-point count and, where the jobs' farm counts
        differ, every job's farms and k-points.
        """

        differ = len(set(farms)) > 1
        details = []
        for (label, kpoints), count in zip(self._kpoint_counts, farms):
            if not differ:
                if kpoints.count is None:
                    details.append(f"{label}: {kpoints.reason}")
                continue
            farming = plural(count, "task farm") if count > 1 else "no task farming"
            points = (
                f"no k-point count ({kpoints.reason})"
                if kpoints.count is None
                else plural(int(kpoints.count), "k-point")
            )
            details.append(f"{label}: {farming}, {points}")
        return details

    def _farm_hint_text(self, farms: list[int]) -> str:
        """Say how many task farms the jobs use; empty when the k-point text says it."""

        farmed = [count for count in farms if count > 1]
        if not farmed:
            return ""
        low, high = min(farmed), max(farmed)
        amount = f"{low} task farms" if low == high else f"{low} to {high} task farms"
        if len(farms) == 1:
            # ``_kpoint_hint_text`` names the farms of one job with a count.
            return "" if self._kpoint_counts[0][1].known else f"The job uses {amount}."
        if len(farmed) < len(farms):
            return f"{plural(len(farmed), 'job uses', 'jobs use')} {amount}."
        return f"Each job uses {amount}." if low == high else f"The jobs use {amount}."

    def _kpoint_hint_text(self) -> str:
        """Say how many k-points the jobs' initial SCF uses, and how many jobs have no count."""

        if not self._kpoint_counts:
            return ""
        counts = sorted({int(k.count) for _, k in self._kpoint_counts if k.count is not None})
        reasons = [k.reason for _, k in self._kpoint_counts if k.count is None]
        shared = reasons[0] if reasons and len(set(reasons)) == 1 else ""
        total = len(self._kpoint_counts)
        if not counts:
            if total == 1:
                return f"No k-point count: {shared}."
            if shared:
                return f"No k-point count for these {total} jobs: {shared}."
            return f"No k-point count for these {total} jobs."
        known = total - len(reasons)
        if total == 1:
            farms = self._job_farms()[0]
            points = plural(counts[0], "k-point")
            text = (
                f"{farms} task farms, each with {points} in the initial SCF."
                if farms > 1
                else f"The initial SCF uses {points}."
            )
        elif not reasons and len(counts) == 1:
            text = f"Each job's initial SCF uses {plural(counts[0], 'k-point')}."
        elif not reasons:
            text = f"The jobs' initial SCFs use {counts[0]} to {counts[-1]} k-points."
        elif known == 1:
            text = f"One job's initial SCF uses {plural(counts[0], 'k-point')}."
        elif len(counts) == 1:
            text = f"{known} jobs' initial SCFs each use {plural(counts[0], 'k-point')}."
        else:
            text = f"{known} jobs' initial SCFs use {counts[0]} to {counts[-1]} k-points."
        if reasons:
            missing = plural(len(reasons), "job has", "jobs have")
            text += f" {missing} no k-point count" + (f": {shared}." if shared else ".")
        return text

    def _on_balanced_choice(self, index: int) -> None:
        """Set the core count to the balanced choice picked."""

        value = self._balanced_combo.itemData(index) if index >= 0 else None
        if value is not None and int(value) != self._num_processes_spin.value():
            self._num_processes_spin.setValue(int(value))

    def _refresh_kpoint_balance(self) -> None:
        """Show the core count among the balanced choices, or flag a possible imbalance."""

        total = self._num_processes_spin.value()
        combo = self._balanced_combo
        combo.blockSignals(True)
        combo.setCurrentIndex(combo.findData(total))
        combo.blockSignals(False)
        note = self._balance_note_text(total)
        self._balance_note.setText(note)
        self._form.setRowVisible(self._balance_note, bool(note))
        self._kpoint_description = " ".join(
            text for text in (self._kpoint_hint.text(), self._kpoint_details, note) if text
        )
        self._describe_core_count()
        self._fit_hint_heights()

    def _balance_note_text(self, total: int) -> str:
        """Say where ``total`` cores share the k-points unevenly.

        Cores that do not divide into a job's farms are left to the farm check,
        which already says so under the core count.
        """

        uneven = [
            job
            for job in self._known_kpoint_jobs()
            if total % job.farms == 0 and not is_balanced(total, job)
        ]
        if not uneven:
            return ""
        if len(set(uneven)) > 1:
            return (
                f"{plural(total, 'core')} do not share the k-points of "
                f"{plural(len(uneven), 'job')} evenly."
            )
        job = uneven[0]
        cores = plural(total // job.farms, "core")
        share = f"do not share {plural(job.kpoints, 'k-point')} evenly."
        text = f"Each farm gets {cores}, which {share}" if job.farms > 1 else f"{cores} {share}"
        jobs = len(self._kpoint_counts)
        if len(uneven) == jobs:
            return text
        return f"For {len(uneven)} of {jobs} jobs, {text[0].lower()}{text[1:]}"

    def _describe_core_count(self) -> None:
        """Give the core count its block, farm warning and k-point notes for a screen reader."""

        self._num_processes_spin.setAccessibleDescription(
            " ".join(
                text
                for text in (
                    self._cores_issue.text(),
                    self._farm_warning.text(),
                    self._kpoint_description,
                )
                if text
            )
        )

    def selected_processes_per_node(self) -> int | None:
        """The chosen processes per node, or ``None`` when the scheduler places them."""

        if not self._is_addqueue_cluster():
            return None
        value = self._placement_combo.currentData()
        return int(value) if value is not None else None

    def _rebuild_placement_options(self, keep: int | None) -> None:
        """List the equal splits of the total, keeping ``keep`` selected.

        A kept value that no longer fits the total stays in the list, marked
        as not possible, so the request is never changed behind the user's
        back; the hint says why and OK is disabled until another entry is picked.
        """

        total = self._num_processes_spin.value()
        node_groups = self._node_groups()
        combo = self._placement_combo
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(_SCHEDULER_PLACEMENT_TEXT, None)
        for placement in equal_placements(total, node_groups):
            combo.addItem(
                f"{plural(placement.nodes, 'node')} × {placement.per_node} per node",
                placement.per_node,
            )
        if keep is not None:
            index = combo.findData(int(keep))
            if index < 0:
                combo.addItem(f"{int(keep)} per node (not possible)", int(keep))
                index = combo.count() - 1
            combo.setCurrentIndex(index)
        combo.blockSignals(False)
        self._refresh_placement()

    def _refresh_placement(self) -> None:
        """Show the request the placement sends, or why it cannot be sent."""

        self._refresh_blocks()

    def selected_cluster_name(self) -> str:
        return self._cluster_combo.currentText().strip()

    def selected_cluster_config(self) -> ClusterConfig | None:
        return self._cluster_configs.get(self.selected_cluster_name())

    def password(self) -> str:
        return self._target_secret_edit.text()

    def credentials(self) -> SSHCredentials:
        return self._resolved_credentials or self._manual_credentials()

    def _selected_mem_per_cpu_gb(self) -> float | None:
        """Return the per-CPU memory request, or ``None`` to emit no directive."""

        if self._is_addqueue_cluster() or not self._mem_per_cpu_check.isChecked():
            return None
        value = float(self._mem_per_cpu_edit.value())
        return value if value > 0 else None

    def selected_queue_name(self) -> str:
        return self._queue_combo.currentText().strip()

    def config(self) -> ClusterSubmissionConfig:
        addqueue = self._is_addqueue_cluster()
        return ClusterSubmissionConfig(
            cluster_name=self.selected_cluster_name(),
            working_directory=self._working_directory_edit.text().strip(),
            username=self._username_edit.text().strip(),
            num_processes=self._num_processes_spin.value(),
            walltime=self._walltime_edit.text().strip(),
            queue_name=self.selected_queue_name(),
            memory_gb=float(self._memory_spin.value()) if addqueue else None,
            mem_per_cpu_gb=self._selected_mem_per_cpu_gb(),
            comment=self._comment_edit.text().strip() if addqueue else "",
            processes_per_node=self.selected_processes_per_node(),
        )

    def _apply_cluster_defaults(self) -> None:
        # Start the new cluster on "Scheduler decides" before its defaults change
        # the total, so the previous cluster's split is never checked against it.
        self._rebuild_placement_options(None)
        config = self.selected_cluster_config()
        if config is None:
            self._working_directory_edit.setText("")
            self._username_edit.setText("")
            self._queue_combo.clear()
            self._num_processes_spin.setValue(1)
            self._walltime_edit.setText("01:00:00")
            self._apply_mem_per_cpu_default(None)
            self._set_auth_hint_text("No cluster selected.")
            self._set_password_row_visible(True)
            self._refresh_scheduler_controls()
            return

        self._automatic_working_directory = self._default_submission_working_directory(
            config, config.username
        )
        self._working_directory_edit.setText(self._automatic_working_directory)
        self._username_edit.setText(config.username)
        self._queue_combo.blockSignals(True)
        self._queue_combo.clear()
        self._queue_combo.addItems(config.queue_names())
        self._queue_combo.setEditText(config.default_queue_name)
        self._queue_combo.blockSignals(False)
        self._apply_queue_defaults()
        self._comment_edit.setText("")
        self._target_secret_edit.setText("")
        self._jump_secret_edit.setText("")
        self._resolved_credentials = None
        self._refresh_scheduler_controls()
        self._refresh_connection_state()

    def _refresh_auth_hint(self, config: ClusterConfig, reuse_connection: bool) -> None:
        if reuse_connection:
            active_user = self._username_edit.text().strip() or self._connected_username
            self._set_auth_hint_text(
                f"Active SSH connection detected for this cluster as '{active_user}'. "
                "Passwords/passphrases are not required for this submission."
            )
        elif uses_stored_passwords(config):
            store = credential_store_for_display()
            self._set_auth_hint_text(
                f"{store.sentence_name} passwords are enabled for this cluster. "
                f"MuFinder will read the Physics and Glamdring passwords from the {store.short_name} when you submit."
            )
        elif config.jump_host_enabled:
            self._set_auth_hint_text(self._jump_host_auth_hint(config))
        elif config.auth_method == "password":
            self._set_auth_hint_text(
                "Password authentication is enabled for this cluster. "
                "Enter your password when submitting."
            )
        else:
            self._set_auth_hint_text(
                "This cluster uses SSH keys. Enter a passphrase only if your private key is encrypted."
            )

    def _selected_queue_config(self) -> ClusterConfig | None:
        """The selected cluster as it applies to the selected queue."""

        config = self.selected_cluster_config()
        if config is None:
            return None
        return config.for_queue(self.selected_queue_name())

    def _on_queue_activated(self) -> None:
        """Apply a picked queue's defaults; leave the fields alone for a typed one.

        An editable combo also reports Enter on typed text as an activation. A
        name the profile does not list has no defaults of its own, so the
        resources the user set stay as they are.
        """

        config = self.selected_cluster_config()
        if config is not None and self.selected_queue_name() in config.queue_names():
            self._apply_queue_defaults()
        else:
            self._refresh_queue_hint()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API naming.
        """Let Enter in the queue box commit the name without submitting the dialog.

        The queue combo has already committed the text, and reported a listed
        queue's activation, by the time the key it leaves unhandled reaches the
        dialog. Enter anywhere else, or with other modifiers, goes to the
        default button as usual.
        """

        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        focused = self.focusWidget()
        if (
            event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and modifiers == Qt.KeyboardModifier.NoModifier
            and focused is not None
            and (focused is self._queue_combo or self._queue_combo.isAncestorOf(focused))
        ):
            self._refresh_queue_hint()
            event.accept()
            return
        super().keyPressEvent(event)

    def _apply_queue_defaults(self) -> None:
        """Fill the resource fields from the selected queue's defaults."""

        config = self._selected_queue_config()
        if config is None:
            return
        self._num_processes_spin.setValue(max(1, int(config.cores_per_node)))
        self._walltime_edit.setText(config.default_walltime)
        self._memory_spin.setValue(
            7.5 if config.default_memory_gb is None else float(config.default_memory_gb)
        )
        self._apply_mem_per_cpu_default(config.default_mem_per_cpu_gb)
        self._refresh_queue_hint()

    @staticmethod
    def _issue_label(name: str, parent: QWidget) -> QLabel:
        """A field's block: shown under it, and OK stays disabled while it shows."""

        label = QLabel(parent)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        label.setAccessibleName(name)
        style_error_text(label)
        return label

    @staticmethod
    def _warning_label(name: str, parent: QWidget) -> QLabel:
        label = QLabel(parent)
        label.setWordWrap(True)
        # Height kept for the narrowest width goes below the text, not around it.
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        label.setAccessibleName(name)
        style_warning_text(label)
        return label

    def _refresh_queue_hint(self) -> None:
        """Say what limits the queue has, and warn about what the template ignores.

        The walltime limit is a hint under the queue's warning; the queue and
        memory warnings sit under their own fields, which carry them as their
        accessible description too (``_refresh_blocks``).
        """

        config = self.selected_cluster_config()
        queue_name = self.selected_queue_name()
        hint = ""
        notes = SubmissionTemplateNotes()
        if config is not None:
            notes = submission_template_notes(
                config,
                queue_name=queue_name,
                memory_requested=self._mem_per_cpu_check.isChecked(),
            )
            max_walltime = config.max_walltime_for_queue(queue_name)
            if max_walltime:
                hint = f"Maximum walltime on this queue: {max_walltime}."
        self._queue_hint.setText(hint)
        self._form.setRowVisible(self._queue_hint, bool(hint))
        self._queue_warning.setText(notes.queue)
        self._form.setRowVisible(self._queue_warning, bool(notes.queue))
        self._memory_warning.setText(notes.memory)
        self._form.setRowVisible(self._memory_warning, bool(notes.memory))
        self._template_notes = notes
        # The queue decides the maximum walltime and which nodes apply, and the
        # fields carry the notes; rebuilding the placements refreshes the blocks.
        self._rebuild_placement_options(self.selected_processes_per_node())

    def _fit_hint_heights(self) -> None:
        """Set the minimum width, and give each wrapped label the height its lines need there.

        The minimum width is ``_MINIMUM_WIDTH`` at the text size in use, no
        wider than the screen, and never narrower than the form's own minimum.
        Qt counts a wrapped label at one line in the dialog's minimum height, so
        a hint that wraps onto more would be clipped with the dialog at its
        smallest, and a job summary that wraps would squeeze the form under it.
        A label on one line, or hidden, reserves nothing. The rows
        shown decide the label column's width, so a change of rows refits too.
        """

        self.ensurePolished()
        width = scaled_to_text(_MINIMUM_WIDTH)
        screen = self.screen()
        if screen is not None:
            frame = max(self.frameGeometry().width() - self.width(), 0)
            width = min(width, screen.availableGeometry().width() - frame)
        outer = self.layout().contentsMargins()
        # A floor on the full-width button row, so Qt keeps the form's own
        # minimum wherever that is wider.
        self._button_box.setMinimumWidth(width - outer.left() - outer.right())
        margins = (self.layout(), self._form.parentWidget(), self._form)
        row_width = width - sum(
            item.contentsMargins().left() + item.contentsMargins().right() for item in margins
        )
        labels = (
            self._form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            for row in range(self._form.rowCount())
        )
        label_column = max(
            (
                item.widget().sizeHint().width()
                for item in labels
                if item is not None and item.widget() is not None and not item.widget().isHidden()
            ),
            default=0,
        )
        field_width = row_width - label_column - self._form.horizontalSpacing()
        if self._form_scrolls:
            field_width -= self._scroll.verticalScrollBar().sizeHint().width()
        for hint, hint_width in (
            (self._summary_label, width - outer.left() - outer.right()),
            (self._queue_issue, field_width),
            (self._queue_hint, field_width),
            (self._queue_warning, field_width),
            (self._cores_issue, field_width),
            (self._farm_warning, field_width),
            (self._walltime_issue, field_width),
            (self._memory_warning, field_width),
            (self._memory_issue, field_width),
            (self._memory_hint, field_width),
            (self._placement_issue_label, field_width),
            (self._placement_hint, field_width),
            (self._kpoint_hint, field_width),
            (self._balance_note, field_width),
        ):
            hint.setMinimumHeight(0)
            needed = hint.heightForWidth(hint_width) if hint.text() and not hint.isHidden() else 0
            # A one-line hint holds one line too: left to its own minimum, a
            # label wrapped while it was narrow can keep asking for two.
            hint.setMinimumHeight(needed)
        self._fit_to_screen()
        # Rows shown or hidden after this call settle with the next events.
        if not self._fit_pending:
            self._fit_pending = True
            QTimer.singleShot(0, self._fit_when_settled)

    def _fit_when_settled(self) -> None:
        if not isValid(self):
            return
        self._fit_pending = False
        self._fit_to_screen()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt override
        """Fit again once shown, when the window frame's height is known."""

        super().showEvent(event)
        QTimer.singleShot(0, lambda: isValid(self) and self._settle_on_screen())

    def _settle_on_screen(self) -> None:
        """Fit to the screen, opening no taller than the form needs."""

        self._fit_to_screen()
        self.layout().activate()
        self.resize(
            self.width(),
            min(
                max(_INITIAL_HEIGHT, self.minimumSizeHint().height()),
                self.maximumHeight(),
            ),
        )
        clamp_to_screen(self)
        window = self.windowHandle()
        if window is not None and not self._watching_screen:
            self._watching_screen = True
            window.screenChanged.connect(lambda *_: isValid(self) and self._fit_to_screen())
        if self._revealed_block is not None:
            self._show_block(self._revealed_block)

    def _frame_height(self) -> int:
        """The height the window frame adds, estimated until the window manager reports it.

        A decorated window's frame is known only once the window manager has
        placed it, after the dialog has opened; until then the style's title
        bar and frame stand in for it, so the dialog does not open taller
        than the screen by its title bar.
        """

        measured = self.frameGeometry().height() - self.height()
        if measured > 0:
            return measured
        if QGuiApplication.platformName() in {"offscreen", "minimal"} or (
            self.windowFlags() & Qt.WindowType.FramelessWindowHint
        ):
            return 0
        style = self.style()
        return style.pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight, None, self) + (
            2 * style.pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, None, self)
        )

    def moveEvent(self, event: QMoveEvent) -> None:  # noqa: N802 - Qt override
        super().moveEvent(event)
        self._refit_when_framed()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._refit_when_framed()

    def _refit_when_framed(self) -> None:
        """Fit again, and move onto the screen, when the reported frame differs from the fit's.

        The window manager reports the frame after the dialog has opened; a
        refit uses the reported frame, so it is asked for once per change.
        """

        if not self.isVisible() or self._refit_queued:
            return
        measured = self.frameGeometry().height() - self.height()
        if measured <= 0 or measured == self._fitted_frame:
            return
        self._refit_queued = True

        def refit() -> None:
            if isValid(self):
                self._refit_queued = False
                self._settle_on_screen()

        QTimer.singleShot(0, refit)

    def _fit_to_screen(self) -> None:
        """Show the whole form where the screen has room, otherwise let it scroll.

        The scroll area asks for the form's full minimum height, so on a tall
        enough screen the dialog looks as it would without one. Where the
        summary, the form and the buttons together are taller than the
        screen's available height, the dialog is capped at that height and the
        form scrolls, keeping OK and Cancel on screen.
        """

        content = self._scroll.widget()
        # The hints' new heights reach the form's cached sizes only once its
        # layouts are asked again.
        self._form.invalidate()
        content.layout().invalidate()
        content_size = content.minimumSizeHint()
        # The form lays its wrapped rows out for the width it is given.
        content_height = content_size.height()
        room = None
        screen = self.screen()
        if screen is not None:
            self._fitted_frame = self._frame_height()
            available = available_screen_area(screen).height() - self._fitted_frame
            outer = self.layout().contentsMargins()
            spacing = self.layout().spacing()
            others = (
                outer.top()
                + outer.bottom()
                + max(
                    self._summary_label.minimumSizeHint().height(),
                    self._summary_label.minimumHeight(),
                )
                + self._button_box.sizeHint().height()
                + 2 * spacing
            )
            room = available - others
            if room >= scaled_to_text(_MINIMUM_SCROLL_HEIGHT):
                room = max(room, scaled_to_text(_MINIMUM_SCROLL_HEIGHT))
            room = max(room, 1)
            self.setMaximumHeight(available)
            if self.height() > available:
                self.resize(self.width(), available)
        scrolls = room is not None and content_height > room
        height = room if scrolls else content_height
        bar = self._scroll.verticalScrollBar().sizeHint().width() if scrolls else 0
        self._scroll.setMinimumSize(content_size.width() + bar, height)
        if scrolls != self._form_scrolls and not self._refitting:
            # The scroll bar takes width from the hints, so they wrap again,
            # once: a refit that flips back is left as it is.
            self._form_scrolls = scrolls
            self._refitting = True
            try:
                self._fit_hint_heights()
            finally:
                self._refitting = False
        if self.isVisible():
            # Grown rows may push the bottom edge, and the buttons, off screen.
            QTimer.singleShot(0, lambda: isValid(self) and clamp_to_screen(self))

    def _apply_initial_config(self, *, default_cluster_name: str | None) -> None:
        config = self._initial_config
        if config is None:
            return

        selected_cluster_name = self.selected_cluster_name().strip()
        initial_cluster_name = config.cluster_name.strip()
        if not selected_cluster_name or not initial_cluster_name:
            return
        if selected_cluster_name.casefold() != initial_cluster_name.casefold():
            return
        if (
            default_cluster_name
            and selected_cluster_name.casefold() != default_cluster_name.strip().casefold()
        ):
            return

        if config.queue_name.strip():
            self._queue_combo.setEditText(config.queue_name.strip())
            self._apply_queue_defaults()
        # A submission recorded with the name an earlier preset shipped holds a
        # directory built from it too, so neither is offered again.
        if config.username.strip() != PLACEHOLDER_USERNAME:
            if config.working_directory.strip():
                self._working_directory_edit.setText(config.working_directory.strip())
            if config.username.strip():
                self._username_edit.setText(config.username.strip())
        if int(config.num_processes) > 0:
            self._num_processes_spin.setValue(int(config.num_processes))
        self._walltime_edit.setText(config.walltime.strip())

        if self._is_addqueue_cluster():
            if config.memory_gb is not None:
                self._memory_spin.setValue(float(config.memory_gb))
            self._comment_edit.setText(config.comment.strip())
            self._rebuild_placement_options(config.processes_per_node)
        else:
            self._apply_mem_per_cpu_default(config.mem_per_cpu_gb)

        self._refresh_connection_state()

    def _apply_mem_per_cpu_default(self, mem_per_cpu_gb: float | None) -> None:
        """Seed the per-CPU memory row, treating ``None`` as "do not request"."""

        enabled = mem_per_cpu_gb is not None and float(mem_per_cpu_gb) > 0
        self._mem_per_cpu_check.setChecked(enabled)
        self._mem_per_cpu_edit.setValue(
            float(mem_per_cpu_gb) if enabled else _DEFAULT_MEM_PER_CPU_GB
        )
        self._mem_per_cpu_edit.setEnabled(enabled)

    def _set_auth_hint_text(self, text: str) -> None:
        self._auth_hint.setText(text)
        minimum_height = self._auth_hint.fontMetrics().lineSpacing() + 6
        self._auth_hint.setMinimumHeight(max(minimum_height, self._auth_hint.sizeHint().height()))
        self._auth_hint.updateGeometry()

    def _job_summary_text(self) -> str:
        job_count = len(self._job_labels)
        prefix = f"You are about to submit {plural(job_count, 'job')}"
        if not self._job_labels:
            return f"{prefix}."
        displayed_labels = self._job_labels[:4]
        summary = ", ".join(displayed_labels)
        remaining = job_count - len(displayed_labels)
        if remaining > 0:
            return f"{prefix}: {summary}, and {remaining} more."
        return f"{prefix}: {summary}."

    def _set_password_row_visible(self, visible: bool) -> None:
        self._refresh_credential_rows(visible)

    def _refresh_credential_rows(self, visible: bool) -> None:
        config = self.selected_cluster_config()
        target_visible = visible
        jump_visible = visible and config is not None and config.jump_host_enabled

        if config is not None:
            self._target_secret_label.setText(self._secret_label(config.name, config.auth_method))
            self._jump_secret_label.setText(self._jump_secret_label_text(config))

        if config is not None and uses_stored_passwords(config):
            target_visible = False
            jump_visible = False

        for widget in (self._target_secret_label, self._target_secret_edit):
            widget.setVisible(target_visible)
            widget.setEnabled(target_visible)
        for widget in (self._jump_secret_label, self._jump_secret_edit):
            widget.setVisible(jump_visible)
            widget.setEnabled(jump_visible)
        self._fit_hint_heights()

    def _has_active_connection_for_selected(self) -> bool:
        config = self.selected_cluster_config()
        if config is None:
            return False
        return can_reuse_cluster_connection(
            replace(config, username=self._username_edit.text().strip()),
            is_connected=self._connected_config is not None or bool(self._connected_cluster_name),
            connected_config=self._connected_config,
            connected_cluster_name=self._connected_cluster_name,
            connected_username=self._connected_username,
        )

    def _refresh_connection_state(self) -> None:
        reuse_connection = self._has_active_connection_for_selected()
        config = self.selected_cluster_config()
        if config is not None:
            self._refresh_auth_hint(config, reuse_connection)
        self._refresh_credential_rows(not reuse_connection)

    @staticmethod
    def _secret_text(edit: QLineEdit) -> str | None:
        text = edit.text().strip()
        return text or None

    def _manual_credentials(self) -> SSHCredentials:
        return SSHCredentials(
            target_secret=self._secret_text(self._target_secret_edit),
            jump_secret=self._secret_text(self._jump_secret_edit),
        )

    @staticmethod
    def _secret_label(system_name: str, auth_method: str) -> str:
        if auth_method.strip().lower() == "password":
            return f"{system_name} password"
        return f"{system_name} key passphrase"

    def _jump_secret_label_text(self, config: ClusterConfig) -> str:
        system_name = "Physics" if self._is_physics_bastion(config) else "Jump host"
        return self._secret_label(system_name, config.jump_auth_method)

    @staticmethod
    def _is_physics_bastion(config: ClusterConfig) -> bool:
        return config.jump_hostname.strip().casefold() == "bastion.physics.ox.ac.uk"

    def _jump_host_auth_hint(self, config: ClusterConfig) -> str:
        target_label = (
            "password" if config.auth_method.strip().lower() == "password" else "key passphrase"
        )
        jump_system = "Physics" if self._is_physics_bastion(config) else "jump-host"
        jump_label = (
            "password"
            if config.jump_auth_method.strip().lower() == "password"
            else "key passphrase"
        )
        optional_note = (
            " Key passphrase fields can be left blank when the corresponding private key is not encrypted."
            if "key passphrase" in {target_label, jump_label}
            else ""
        )
        return (
            "This cluster connects through an SSH jump host. "
            f"Use the {jump_system} {jump_label} and cluster {target_label} fields above."
            f"{optional_note}"
        )

    def _is_addqueue_cluster(self) -> bool:
        config = self.selected_cluster_config()
        if config is None:
            return False
        return config.queue_system.strip().lower() == "addqueue"

    def _refresh_scheduler_controls(self) -> None:
        addqueue = self._is_addqueue_cluster()
        self._memory_label.setVisible(addqueue)
        self._memory_spin.setVisible(addqueue)
        self._comment_label.setVisible(addqueue)
        self._comment_edit.setVisible(addqueue)
        # --mem-per-cpu is a SLURM batch-script directive; addqueue takes its
        # memory request through the "Memory per core" argument above instead.
        self._mem_per_cpu_check.setVisible(not addqueue)
        self._mem_per_cpu_edit.setVisible(not addqueue)
        # Equal placement is an addqueue argument (-n NxP); SLURM jobs never send it.
        # Its request line shows from ``_refresh_blocks``, while it can be sent.
        self._form.setRowVisible(self._placement_combo, addqueue)
        if addqueue:
            self._walltime_edit.setPlaceholderText("Optional for addqueue (HH:MM:SS)")
        else:
            self._walltime_edit.setPlaceholderText("HH:MM:SS")
        # The memory field the checks read follows the queue system.
        self._refresh_blocks()

    def _on_username_changed(self) -> None:
        """Follow the username in a directory built from it, unless it was edited."""

        config = self.selected_cluster_config()
        if (
            config is not None
            and self._working_directory_edit.text().strip() == self._automatic_working_directory
        ):
            self._automatic_working_directory = self._default_submission_working_directory(
                config, self._username_edit.text()
            )
            self._working_directory_edit.setText(self._automatic_working_directory)
        self._refresh_connection_state()

    def _default_submission_working_directory(self, config: ClusterConfig, username: str) -> str:
        base = config.working_directory_for(username).rstrip("/")
        if not base:
            return ""
        result = base
        for component in (self._project_name, self._workflow_type):
            if not component:
                continue
            result = f"{result}/{component.strip('/')}"
        return result

    @staticmethod
    def _sanitize_path_component(value: str) -> str:
        collapsed = re.sub(r"\s+", "_", value.strip())
        return re.sub(r"[^A-Za-z0-9._-]", "_", collapsed)

    @classmethod
    def _sanitize_path_fragment(cls, value: str) -> str:
        parts = [
            cls._sanitize_path_component(part) for part in value.strip().split("/") if part.strip()
        ]
        return "/".join(part for part in parts if part)

    def _refuse_missing_username(self, username: str) -> bool:
        """Say which username is missing and offer its profile; return whether one is."""

        cluster = self.selected_cluster_config()
        if cluster is None:
            return False
        issue = replace(cluster, username=username).missing_username_issue()
        if not issue:
            return False
        text = f"{issue} Set it in Setup > HPC clusters before submitting."
        if self._edit_cluster is None:
            QMessageBox.warning(self, "Missing username", text)
            return True
        choice = workflow_table_utils.confirm_choice(
            self,
            "Missing username",
            text,
            [("setup", "Open Setup > HPC clusters…"), ("cancel", "Cancel")],
            default="cancel",
            escape="cancel",
            icon=QMessageBox.Icon.Warning,
        )
        if choice == "setup":
            self._reload_clusters(self._edit_cluster(self, cluster.name))
        return True

    def _reload_clusters(self, configs: list[ClusterConfig]) -> None:
        """Show the clusters as saved, keeping what was typed for the selected one."""

        typed = self.config()
        before = self.selected_cluster_config()
        automatic_directory = typed.working_directory == self._automatic_working_directory
        target_secret = self._target_secret_edit.text()
        jump_secret = self._jump_secret_edit.text()
        self._cluster_configs = {config.name: config for config in configs}
        self._cluster_combo.blockSignals(True)
        self._cluster_combo.clear()
        self._cluster_combo.addItems(list(self._cluster_configs))
        # A renamed or removed cluster leaves nothing selected, so the next OK
        # asks for a choice instead of submitting to whichever cluster is first.
        self._cluster_combo.setCurrentIndex(self._cluster_combo.findText(typed.cluster_name))
        self._cluster_combo.blockSignals(False)
        self._apply_cluster_defaults()
        self._initial_config = replace(
            typed,
            working_directory="" if automatic_directory else typed.working_directory,
        )
        self._apply_initial_config(default_cluster_name=None)
        after = self.selected_cluster_config()
        if self.selected_cluster_name() == typed.cluster_name and after is not None:
            # A queue cleared to the scheduler's default stays cleared.
            if not typed.queue_name:
                self._queue_combo.setEditText("")
            # Typed secrets, and an open connection, serve only the endpoints and
            # sign-in methods they were for; otherwise the secrets are asked again.
            same_target = before is not None and same_credential_target(
                replace(before, username=typed.username),
                replace(after, username=typed.username),
            )
            if same_target:
                self._target_secret_edit.setText(target_secret)
                self._jump_secret_edit.setText(jump_secret)
            else:
                self._connected_cluster_name = ""
                self._refresh_connection_state()
        self._refresh_blocks()

    def _accept_if_valid(self) -> None:
        # Each block is already shown under its field with OK disabled; this
        # guard keeps any other route to accept from going round them.
        if self._blocks():
            self._refresh_blocks()
            return
        config = self.config()
        if not config.cluster_name:
            QMessageBox.warning(self, "Missing cluster", "Choose which configured cluster to use.")
            return
        if self._refuse_missing_username(config.username):
            return
        if not config.working_directory:
            QMessageBox.warning(
                self,
                "Missing working directory",
                "Enter the remote working directory where MuFinder should create job folders.",
            )
            return
        if not config.walltime and not self._is_addqueue_cluster():
            QMessageBox.warning(
                self,
                "Missing walltime",
                "Enter a maximum runtime in HH:MM:SS format.",
            )
            return

        selected = self.selected_cluster_config()
        if selected is not None and not self._has_active_connection_for_selected():
            manual_credentials = self._manual_credentials()
            if uses_stored_passwords(selected):
                resolved = resolve_cluster_credentials(
                    self,
                    replace(selected, username=config.username),
                    manual_credentials=manual_credentials,
                    prompt_optional_key=False,
                )
                if resolved is None:
                    return
                self._resolved_credentials = resolved
            elif (
                selected.jump_host_enabled
                and selected.jump_auth_method == "password"
                and not manual_credentials.jump_secret
            ):
                QMessageBox.warning(
                    self,
                    "Missing jump host password",
                    "Enter the jump-host password to continue with this submission.",
                )
                return
            if (
                not uses_stored_passwords(selected)
                and selected.auth_method == "password"
                and not manual_credentials.target_secret
            ):
                QMessageBox.warning(
                    self,
                    "Missing cluster password",
                    "Enter the cluster password to continue with this submission.",
                )
                return

        self.accept()
