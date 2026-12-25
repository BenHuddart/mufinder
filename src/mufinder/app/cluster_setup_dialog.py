"""Dialog for configuring remote HPC cluster connections."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.icons import icon
from mufinder.app.table_keyboard import TabStopTable
from mufinder.app import workflow_table_utils
from mufinder.app.cluster_connection_check import ClusterConnectionCheck
from mufinder.app.cluster_ui_utils import (
    format_cluster_connection_error,
    prompt_for_cluster_credentials,
    prompt_to_trust_host_key,
    show_detailed_warning,
)
from mufinder.app.decimal_input import DecimalLineEdit
from mufinder.app.template_editor_dialog import TemplateEditorDialog
from mufinder.app.theme import (
    SPACING,
    page_margins,
    reading_scroll_area,
    style_help_button,
    style_hint_text,
    style_inline_group,
    style_tab_widget,
    style_transparent_surface,
    style_warning_text,
    track_item_view_corners,
)
from mufinder.app.workflow_table_utils import bind_delete_shortcuts
from mufinder.cluster_setup import (
    builtin_cluster,
    builtin_profile_differences,
    content_lost_by_update,
    load_cluster_configs,
    moved_memory_request,
    queue_system_change,
    save_cluster_configs,
    with_builtin_cluster_properties,
)
from mufinder.domain.cluster import (
    ADDQUEUE_MEMORY_FIELD,
    SLURM_MEMORY_FIELD,
    ClusterConfig,
    ClusterNodeGroup,
    ClusterQueue,
)
from mufinder.domain.text import plural
from mufinder.services.cluster_queues import node_group_issues, queue_issues, walltime_issue
from mufinder.services.script_template import (
    CUSTOM_TEMPLATE_LABEL,
    builtin_template_text,
    is_builtin_template,
    template_display_name,
    validate_template_text,
)
from mufinder.services.keychain import (
    credential_store_for_display,
    is_glamdring_keychain_supported,
    keychain_setup_help,
    uses_stored_passwords,
)
from mufinder.services.ssh_client import SSHConnection

#: Pre-filled default per-CPU memory request for SLURM cluster profiles. Mirrors
#: ``cluster_submission_dialog._DEFAULT_MEM_PER_CPU_GB``.
_DEFAULT_MEM_PER_CPU_GB = 6.0

_AUTH_METHODS = (("SSH key", "key"), ("Password", "password"))

# Columns of the queue table. Every column but the name is an override; a
# blank cell uses the profile's value from the Scheduler tab.
_QUEUE_NAME_COLUMN = 0
_QUEUE_WALLTIME_COLUMN = 1
_QUEUE_MAX_WALLTIME_COLUMN = 2
_QUEUE_CORES_COLUMN = 3
_QUEUE_MEMORY_COLUMN = 4
_QUEUE_EXECUTABLE_COLUMN = 5
_QUEUE_TEMPLATE_COLUMN = 6
_QUEUE_HEADERS = (
    "Name",
    "Default walltime",
    "Max walltime",
    "Cores per node",
    "Memory (GB)",
    "CASTEP executable",
    "Template script",
)

# Columns of the node table: one row per kind of compute node.
_NODE_COUNT_COLUMN = 0
_NODE_PROCESSES_COLUMN = 1
_NODE_MEMORY_COLUMN = 2
_NODE_HEADERS = ("Nodes", "Processes per node", "Memory per node (GB)")

# The list of differences from a built-in preset shows this many lines and
# scrolls beyond them, so the dialog stays short enough for a small screen.
_DEFAULTS_LIST_LINES = 3


def _plain_number(value: float) -> str:
    """``value`` as typed: ``257`` for a whole number, otherwise its shortest exact form."""

    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _new_cluster_config(name: str) -> ClusterConfig:
    return ClusterConfig(
        name=name,
        hostname="",
        queue_system="SLURM",
        default_walltime="01:00:00",
        keyword_execution_mode="scheduler",
    )


class ClusterSetupDialog(QDialog):
    """Manage persisted cluster configurations.

    Saved clusters are listed on the left; the selected one is edited in the
    tabs on the right. Edits are kept per cluster while switching between
    them and are saved together on ``OK``. ``cluster_name`` opens on that
    cluster, at the first username it is missing.
    """

    def __init__(
        self, *, settings, parent: QWidget | None = None, cluster_name: str | None = None
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._configs: list[ClusterConfig] = load_cluster_configs(settings)
        self._last_username = ""
        # The cluster whose values the form shows, so its edits can be kept
        # before another cluster is loaded.
        self._loaded_index = -1
        self._queue_row_names: list[str] = []
        self._template_path = ""
        # The profile's template text, edited in the template editor.
        self._template_text = ""
        # The built-in a custom file replaced, for 'Use built-in' to go back to:
        # the shown cluster's, and every cluster's seen with one, by name.
        self._builtin_template = ""
        self._builtin_templates: dict[str, str] = {}
        # Set while a cluster's values are put into the form, so the defaults
        # notice is worked out once, from the whole cluster.
        self._loading_form = False

        self.setWindowTitle("Remote cluster connections")
        self.resize(1000, 580)

        layout = QVBoxLayout(self)
        body = QHBoxLayout()
        body.setSpacing(SPACING.md)
        layout.addLayout(body, 1)

        body.addWidget(self._build_cluster_list_panel())

        editor = QVBoxLayout()
        editor.setContentsMargins(0, 0, 0, 0)
        editor.setSpacing(SPACING.sm)
        editor.addWidget(self._build_defaults_notice())
        self._tabs = QTabWidget(self)
        style_tab_widget(self._tabs)
        self._tabs.addTab(self._build_connection_tab(), "Connection")
        self._tabs.addTab(self._build_scheduler_tab(), "Scheduler")
        self._tabs.addTab(self._build_queues_tab(), "Queues")
        self._tabs.addTab(self._build_nodes_tab(), "Nodes")
        editor.addWidget(self._tabs, 1)
        body.addLayout(editor, 1)

        bottom_row = QHBoxLayout()
        self._test_button = QPushButton("Test connection", self)
        self._test_button.setToolTip("Connect to the selected cluster with the settings shown.")
        bottom_row.addWidget(self._test_button)
        bottom_row.addStretch(1)
        self._button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        bottom_row.addWidget(self._button_box)
        layout.addLayout(bottom_row)

        self._connect_signals()
        self._populate_cluster_list()
        self._load_selected_config()
        if cluster_name:
            self._open_on_cluster(cluster_name)

    def _open_on_cluster(self, name: str) -> None:
        if not self._select_cluster(name):
            return
        self._tabs.setCurrentIndex(0)
        if self._jump_enabled_check.isChecked() and self._username_edit.text().strip():
            self._jump_username_edit.setFocus()
        else:
            self._username_edit.setFocus()

    # ------------------------------------------------------------------ layout

    def _build_cluster_list_panel(self) -> QWidget:
        panel = QWidget(self)
        panel.setFixedWidth(190)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.addWidget(QLabel("Saved clusters", panel))
        self._cluster_list = QListWidget(panel)
        self._cluster_list.setAccessibleName("Saved clusters")
        self._cluster_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        # Styled before any row is current: with accessibility on, setting the
        # current row lays the rows out at once, at the height they have then.
        self._cluster_list.ensurePolished()
        panel_layout.addWidget(self._cluster_list, 1)
        buttons = QHBoxLayout()
        self._add_button = QPushButton("Add", panel)
        self._add_button.setToolTip("Add a new cluster.")
        self._duplicate_button = QPushButton("Duplicate", panel)
        self._duplicate_button.setToolTip("Add a copy of the selected cluster.")
        self._remove_button = QPushButton("Remove", panel)
        self._remove_button.setToolTip("Remove the selected cluster (Delete).")
        for button in (self._add_button, self._duplicate_button, self._remove_button):
            buttons.addWidget(button)
        panel_layout.addLayout(buttons)
        return panel

    def _build_defaults_notice(self) -> QWidget:
        """The warning a built-in profile shows when it differs from its preset."""

        notice = QWidget(self)
        style_inline_group(notice)
        notice_layout = QHBoxLayout(notice)
        notice_layout.setContentsMargins(0, 0, 0, 0)
        text_column = QVBoxLayout()
        text_column.setSpacing(SPACING.xs)
        self._defaults_text_column = text_column
        self._defaults_heading = QLabel(notice)
        self._defaults_heading.setTextFormat(Qt.TextFormat.PlainText)
        # One line: a wrapping label is measured narrow before the first layout,
        # which would open the dialog taller than it needs to be.
        style_warning_text(self._defaults_heading)
        text_column.addWidget(self._defaults_heading)
        self._defaults_list = QLabel(notice)
        self._defaults_list.setTextFormat(Qt.TextFormat.PlainText)
        self._defaults_list.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        # A long line wraps rather than scrolling sideways out of sight.
        self._defaults_list.setWordWrap(True)
        self._defaults_scroll = reading_scroll_area(notice)
        self._defaults_scroll.setAccessibleName("Differences from the defaults")
        self._defaults_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        style_transparent_surface(self._defaults_scroll.viewport())
        self._defaults_scroll.setWidget(self._defaults_list)
        # The list is sized here from its text, not by the scroll area, whose
        # measure of a wrapped label can lag a change of text.
        self._defaults_scroll.setWidgetResizable(False)
        text_column.addWidget(self._defaults_scroll)
        notice_layout.addLayout(text_column, 1)
        self._update_defaults_button = QPushButton("Update to defaults", notice)
        self._update_defaults_button.setToolTip(
            "Give the settings listed MuFinder's current values for this cluster. Usernames, "
            "sign-in, the working directory, walltime and memory are kept."
        )
        notice_layout.addWidget(self._update_defaults_button, 0, Qt.AlignmentFlag.AlignTop)
        self._defaults_notice = notice
        notice.setVisible(False)
        return notice

    @staticmethod
    def _new_form() -> QFormLayout:
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        form.setHorizontalSpacing(SPACING.md)
        form.setVerticalSpacing(SPACING.sm)
        return form

    @staticmethod
    def _new_auth_combo(parent: QWidget) -> QComboBox:
        combo = QComboBox(parent)
        for label, method in _AUTH_METHODS:
            combo.addItem(label, method)
        return combo

    @staticmethod
    def _set_auth_method(combo: QComboBox, method: str) -> None:
        combo.setCurrentIndex(max(0, combo.findData(method.strip().lower())))

    def _path_row(self, parent: QWidget, edit: QLineEdit) -> tuple[QWidget, QPushButton]:
        row = QWidget(parent)
        style_inline_group(row)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(edit, 1)
        button = QPushButton("Browse", row)
        row_layout.addWidget(button)
        return row, button

    def _build_connection_tab(self) -> QWidget:
        tab = QWidget(self)
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(page_margins())

        self._ssh_form = self._new_form()
        self._name_edit = QLineEdit(tab)
        self._hostname_edit = QLineEdit(tab)
        self._hostname_edit.setPlaceholderText("e.g. login.cluster.example.ac.uk")
        self._port_spin = QSpinBox(tab)
        self._port_spin.setRange(1, 65535)
        self._port_spin.setValue(22)
        self._username_edit = QLineEdit(tab)
        self._auth_combo = self._new_auth_combo(tab)
        self._key_path_edit = QLineEdit(tab)
        self._key_path_edit.setPlaceholderText("Default SSH keys and agent")
        self._key_path_edit.setAccessibleName("SSH key path")
        self._key_path_row, self._key_browse_button = self._path_row(tab, self._key_path_edit)

        self._keychain_row = QWidget(tab)
        style_inline_group(self._keychain_row)
        keychain_layout = QHBoxLayout(self._keychain_row)
        keychain_layout.setContentsMargins(0, 0, 0, 0)
        store = credential_store_for_display()
        self._keychain_check = QCheckBox(f"Use {store.name} passwords", self._keychain_row)
        keychain_layout.addWidget(self._keychain_check, 1)
        self._keychain_help_button = QToolButton(self._keychain_row)
        self._keychain_help_button.setIcon(icon("help"))
        self._keychain_help_button.setToolTip(f"Show setup instructions for {store.name}.")
        self._keychain_help_button.setAccessibleName(f"Setup instructions for {store.name}")
        style_help_button(self._keychain_help_button)
        keychain_layout.addWidget(self._keychain_help_button)

        self._ssh_form.addRow("Cluster name", self._name_edit)
        self._ssh_form.addRow("Host name", self._hostname_edit)
        self._ssh_form.addRow("Port", self._port_spin)
        self._ssh_form.addRow("Username", self._username_edit)
        self._ssh_form.addRow("Authentication method", self._auth_combo)
        self._ssh_form.addRow("SSH key path", self._key_path_row)
        self._ssh_form.addRow("", self._keychain_row)
        tab_layout.addLayout(self._ssh_form)

        jump_group = QGroupBox("Jump host", tab)
        jump_layout = QVBoxLayout(jump_group)
        self._jump_enabled_check = QCheckBox("Connect through an SSH jump host", jump_group)
        jump_layout.addWidget(self._jump_enabled_check)
        # The fields show only while the box is ticked.
        self._jump_fields = QWidget(jump_group)
        style_inline_group(self._jump_fields)
        self._jump_form = self._new_form()
        self._jump_form.setContentsMargins(0, 0, 0, 0)
        self._jump_fields.setLayout(self._jump_form)
        self._jump_hostname_edit = QLineEdit(self._jump_fields)
        self._jump_port_spin = QSpinBox(self._jump_fields)
        self._jump_port_spin.setRange(1, 65535)
        self._jump_port_spin.setValue(22)
        self._jump_username_edit = QLineEdit(self._jump_fields)
        self._jump_username_edit.setPlaceholderText("your jump host username")
        self._jump_auth_combo = self._new_auth_combo(self._jump_fields)
        self._jump_key_path_edit = QLineEdit(self._jump_fields)
        self._jump_key_path_edit.setPlaceholderText("Default SSH keys and agent")
        self._jump_key_path_edit.setAccessibleName("Jump host SSH key path")
        self._jump_key_path_row, self._jump_key_browse_button = self._path_row(
            self._jump_fields, self._jump_key_path_edit
        )
        self._jump_form.addRow("Host name", self._jump_hostname_edit)
        self._jump_form.addRow("Port", self._jump_port_spin)
        self._jump_form.addRow("Username", self._jump_username_edit)
        self._jump_form.addRow("Authentication method", self._jump_auth_combo)
        self._jump_form.addRow("SSH key path", self._jump_key_path_row)
        jump_layout.addWidget(self._jump_fields)
        tab_layout.addWidget(jump_group)
        tab_layout.addStretch(1)
        return tab

    def _build_scheduler_tab(self) -> QWidget:
        tab = QWidget(self)
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(page_margins())

        self._cluster_form = self._new_form()
        self._queue_system_combo = QComboBox(tab)
        self._queue_system_combo.addItems(["SLURM", "ADDQUEUE"])
        self._working_dir_edit = QLineEdit(tab)
        self._working_dir_edit.setPlaceholderText("e.g. /work/{username}")
        self._working_dir_edit.setToolTip(
            "Where job folders are created. {username} stands for the username on the "
            "Connection tab."
        )
        self._template_path_row = QWidget(tab)
        style_inline_group(self._template_path_row)
        template_layout = QHBoxLayout(self._template_path_row)
        template_layout.setContentsMargins(0, 0, 0, 0)
        self._template_name_label = QLabel(self._template_path_row)
        template_layout.addWidget(self._template_name_label, 1)
        self._template_edit_button = QPushButton("Edit template…", self._template_path_row)
        self._template_edit_button.setToolTip(
            "Edit the job script as text, with a preview of the script it makes."
        )
        template_layout.addWidget(self._template_edit_button)
        self._template_custom_button = QPushButton("Use custom file…", self._template_path_row)
        self._template_custom_button.setToolTip(
            "Use a job script file on this computer. It is read at every submission."
        )
        template_layout.addWidget(self._template_custom_button)
        self._template_file_button = QPushButton("Use template file", self._template_path_row)
        self._template_file_button.setToolTip(
            "Discard the template text and use the file named before it again."
        )
        template_layout.addWidget(self._template_file_button)
        self._template_builtin_button = QPushButton("Use built-in", self._template_path_row)
        template_layout.addWidget(self._template_builtin_button)
        self._castep_exec_edit = QLineEdit(tab)
        self._castep_exec_edit.setPlaceholderText("castep.mpi")
        self._cores_per_node_spin = QSpinBox(tab)
        self._cores_per_node_spin.setRange(1, 4096)
        self._cores_per_node_spin.setValue(1)
        self._walltime_edit = QLineEdit(tab)
        self._walltime_edit.setPlaceholderText("HH:MM:SS")
        self._walltime_edit.setAccessibleName("Default walltime")
        self._default_memory_spin = DecimalLineEdit(tab)
        self._default_memory_spin.setRange(0.1, 2048.0)
        self._default_memory_spin.setDecimals(2)
        self._default_memory_spin.setSingleStep(0.5)
        self._default_memory_spin.setValue(7.5)
        self._default_mem_per_cpu_check = QCheckBox("Request default memory per CPU (GB)", tab)
        self._default_mem_per_cpu_edit = DecimalLineEdit(tab)
        self._default_mem_per_cpu_edit.setAccessibleName("Default memory per CPU (GB)")
        self._default_mem_per_cpu_edit.setRange(0.1, 2048.0)
        self._default_mem_per_cpu_edit.setDecimals(2)
        self._default_mem_per_cpu_edit.setSingleStep(0.5)
        self._default_mem_per_cpu_edit.setValue(_DEFAULT_MEM_PER_CPU_GB)
        self._default_mem_per_cpu_edit.setToolTip(
            "Pre-fills the submission dialog's #SBATCH --mem-per-cpu request. "
            "Leave unchecked to let the cluster's own memory default apply."
        )

        self._cluster_form.addRow("Queue system", self._queue_system_combo)
        self._cluster_form.addRow("Default remote working directory", self._working_dir_edit)
        self._template_label = QLabel("Template script", tab)
        self._cluster_form.addRow(self._template_label, self._template_path_row)
        self._cluster_form.addRow("CASTEP executable", self._castep_exec_edit)
        self._cluster_form.addRow("Cores per node", self._cores_per_node_spin)
        self._walltime_label = QLabel("Default walltime", tab)
        self._cluster_form.addRow(self._walltime_label, self._walltime_edit)
        self._default_memory_label = QLabel("Default memory per core (GB)", tab)
        self._cluster_form.addRow(self._default_memory_label, self._default_memory_spin)
        self._cluster_form.addRow(self._default_mem_per_cpu_check, self._default_mem_per_cpu_edit)
        self._keyword_mode_combo = QComboBox(tab)
        self._keyword_mode_combo.addItem("Scheduler job (recommended)", "scheduler")
        self._keyword_mode_combo.addItem("Login node", "direct")
        self._keyword_mode_combo.setToolTip(
            "Where MuFinder runs CASTEP to build the keyword catalogue. A scheduler job runs on the "
            "default queue, reuses this cluster's job script and is safe where running CASTEP on "
            "the login node is forbidden or discouraged. The login node is quicker when it is "
            "permitted, because nothing waits in a queue."
        )
        self._keyword_shell_init_edit = QLineEdit(tab)
        self._keyword_shell_init_edit.setPlaceholderText("Optional, e.g. module load CASTEP")
        self._keyword_shell_init_edit.setToolTip(
            "Extra commands to run before CASTEP when generating keywords. Usually unnecessary: "
            "the environment setup in this cluster's job script template is reused automatically."
        )
        self._cluster_form.addRow("Generate keywords using", self._keyword_mode_combo)
        self._cluster_form.addRow("Keyword shell init (optional)", self._keyword_shell_init_edit)
        tab_layout.addLayout(self._cluster_form)

        scheduler_note = QLabel(
            "These values apply to every queue. A queue on the Queues tab can override them.",
            tab,
        )
        scheduler_note.setWordWrap(True)
        style_hint_text(scheduler_note)
        tab_layout.addWidget(scheduler_note)

        commands_group = QGroupBox("Scheduler commands", tab)
        commands_form = self._new_form()
        commands_group.setLayout(commands_form)
        self._submit_command_edit = QLineEdit(commands_group)
        self._queue_check_command_edit = QLineEdit(commands_group)
        self._cancel_command_edit = QLineEdit(commands_group)
        self._accounting_command_edit = QLineEdit(commands_group)
        for edit in (
            self._submit_command_edit,
            self._queue_check_command_edit,
            self._cancel_command_edit,
            self._accounting_command_edit,
        ):
            edit.setPlaceholderText("Found on the cluster's PATH")
        commands_form.addRow("Submit command path", self._submit_command_edit)
        commands_form.addRow("Queue check command path", self._queue_check_command_edit)
        commands_form.addRow("Cancel command path", self._cancel_command_edit)
        commands_form.addRow("Accounting command path", self._accounting_command_edit)
        tab_layout.addWidget(commands_group)
        tab_layout.addStretch(1)
        return tab

    def _build_queues_tab(self) -> QWidget:
        tab = QWidget(self)
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(page_margins())

        intro = QLabel(
            "List the queues (partitions) you submit to. The submission dialog offers them and "
            "starts on the default queue. Leave a cell blank to use the value from the Scheduler tab.",
            tab,
        )
        intro.setWordWrap(True)
        style_hint_text(intro)
        tab_layout.addWidget(intro)

        default_row = QHBoxLayout()
        default_row.addWidget(QLabel("Default queue", tab))
        self._default_queue_combo = QComboBox(tab)
        self._default_queue_combo.setAccessibleName("Default queue")
        self._default_queue_combo.setMinimumWidth(180)
        default_row.addWidget(self._default_queue_combo)
        default_row.addStretch(1)
        tab_layout.addLayout(default_row)

        self._queue_table = TabStopTable(0, len(_QUEUE_HEADERS), tab)
        self._queue_table.setAccessibleName("Queues")
        track_item_view_corners(self._queue_table)
        self._queue_table.setHorizontalHeaderLabels(list(_QUEUE_HEADERS))
        self._queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._queue_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._queue_table.verticalHeader().setVisible(False)
        header = self._queue_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        tooltips = {
            _QUEUE_NAME_COLUMN: "The partition or queue name passed to the scheduler",
            _QUEUE_WALLTIME_COLUMN: "Walltime the submission dialog starts with on this queue",
            _QUEUE_MAX_WALLTIME_COLUMN: "Longest walltime this queue accepts; longer submissions are refused",
            _QUEUE_CORES_COLUMN: "Cores per node on this queue's nodes",
            _QUEUE_EXECUTABLE_COLUMN: "CASTEP executable to run on this queue",
            _QUEUE_TEMPLATE_COLUMN: "Job script template for this queue",
        }
        for column, tooltip in tooltips.items():
            item = self._queue_table.horizontalHeaderItem(column)
            if item is not None:
                item.setToolTip(tooltip)
        tab_layout.addWidget(self._queue_table, 1)

        queue_buttons = QHBoxLayout()
        self._add_queue_button = QPushButton("Add queue", tab)
        self._remove_queue_button = QPushButton("Remove queue", tab)
        self._remove_queue_button.setToolTip("Remove the selected queue (Delete).")
        queue_buttons.addWidget(self._add_queue_button)
        queue_buttons.addWidget(self._remove_queue_button)
        queue_buttons.addStretch(1)
        self._edit_queue_template_button = QPushButton("Edit queue template…", tab)
        self._edit_queue_template_button.setToolTip(
            "Give the selected queue a job script of its own, edited as text."
        )
        queue_buttons.addWidget(self._edit_queue_template_button)
        self._clear_queue_template_button = QPushButton("Clear template text", tab)
        self._clear_queue_template_button.setToolTip(
            "Discard the selected queue's own template text, so it uses the template file "
            "named before it, or else the profile's template."
        )
        queue_buttons.addWidget(self._clear_queue_template_button)
        tab_layout.addLayout(queue_buttons)
        return tab

    def _build_nodes_tab(self) -> QWidget:
        tab = QWidget(self)
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(page_margins())

        intro = QLabel(
            "List the compute nodes of the default queue, one row per kind of node. The "
            "submission dialog refuses a request they cannot hold: too many cores, a node "
            "placement or a memory request that fits no node. Leave the memory blank where it "
            "is not known. With no rows nothing is checked.",
            tab,
        )
        intro.setWordWrap(True)
        style_hint_text(intro)
        tab_layout.addWidget(intro)

        self._node_table = TabStopTable(0, len(_NODE_HEADERS), tab)
        self._node_table.setAccessibleName("Node groups")
        track_item_view_corners(self._node_table)
        self._node_table.setHorizontalHeaderLabels(list(_NODE_HEADERS))
        self._node_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._node_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._node_table.verticalHeader().setVisible(False)
        header = self._node_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        tooltips = {
            _NODE_COUNT_COLUMN: "How many nodes of this kind the cluster has",
            _NODE_PROCESSES_COLUMN: "The most MPI processes one of these nodes runs",
            _NODE_MEMORY_COLUMN: "Memory of one of these nodes; blank when not known",
        }
        for column, tooltip in tooltips.items():
            item = self._node_table.horizontalHeaderItem(column)
            if item is not None:
                item.setToolTip(tooltip)
        tab_layout.addWidget(self._node_table, 1)

        node_buttons = QHBoxLayout()
        self._add_node_group_button = QPushButton("Add node group", tab)
        self._remove_node_group_button = QPushButton("Remove node group", tab)
        self._remove_node_group_button.setToolTip("Remove the selected node group (Delete).")
        node_buttons.addWidget(self._add_node_group_button)
        node_buttons.addWidget(self._remove_node_group_button)
        node_buttons.addStretch(1)
        tab_layout.addLayout(node_buttons)
        return tab

    def _connect_signals(self) -> None:
        self._cluster_list.currentRowChanged.connect(
            lambda *_: self._on_cluster_selection_changed()
        )
        self._add_button.clicked.connect(self._add_cluster)
        self._duplicate_button.clicked.connect(self._duplicate_cluster)
        self._remove_button.clicked.connect(self._remove_cluster)
        self._cluster_list_shortcuts = bind_delete_shortcuts(
            self._cluster_list,
            self._remove_cluster,
            context=Qt.ShortcutContext.WidgetShortcut,
        )
        self._name_edit.textEdited.connect(self._rename_selected_list_item)
        self._name_edit.textChanged.connect(lambda *_: self._refresh_name_dependent_controls())
        self._auth_combo.currentTextChanged.connect(lambda *_: self._refresh_auth_controls())
        self._jump_enabled_check.toggled.connect(lambda *_: self._refresh_jump_host_controls())
        self._hostname_edit.textChanged.connect(lambda *_: self._refresh_keychain_controls())
        self._port_spin.valueChanged.connect(self._refresh_keychain_controls)
        self._jump_port_spin.valueChanged.connect(self._refresh_keychain_controls)
        self._auth_combo.currentTextChanged.connect(lambda *_: self._refresh_keychain_controls())
        self._jump_enabled_check.toggled.connect(lambda *_: self._refresh_keychain_controls())
        self._jump_hostname_edit.textChanged.connect(lambda *_: self._refresh_keychain_controls())
        self._jump_auth_combo.currentTextChanged.connect(
            lambda *_: self._refresh_keychain_controls()
        )
        self._jump_auth_combo.currentTextChanged.connect(
            lambda *_: self._refresh_jump_host_controls()
        )
        self._queue_system_combo.currentTextChanged.connect(
            lambda *_: self._refresh_scheduler_controls()
        )
        self._default_mem_per_cpu_check.toggled.connect(self._default_mem_per_cpu_edit.setEnabled)
        self._default_mem_per_cpu_edit.setEnabled(self._default_mem_per_cpu_check.isChecked())
        self._username_edit.editingFinished.connect(self._maybe_sync_working_dir_for_username)
        self._key_browse_button.clicked.connect(self._browse_key_path)
        self._jump_key_browse_button.clicked.connect(self._browse_jump_key_path)
        self._keychain_help_button.clicked.connect(self._show_keychain_help)
        self._template_custom_button.clicked.connect(self._browse_template_path)
        self._template_edit_button.clicked.connect(self._edit_template_text)
        self._template_builtin_button.clicked.connect(self._use_builtin_template)
        self._template_file_button.clicked.connect(self._use_template_file)
        self._add_queue_button.clicked.connect(self._add_queue)
        self._remove_queue_button.clicked.connect(self._remove_queue)
        self._queue_table_shortcuts = bind_delete_shortcuts(
            self._queue_table,
            self._remove_queue,
            context=Qt.ShortcutContext.WidgetShortcut,
        )
        self._queue_table.itemChanged.connect(self._on_queue_item_changed)
        self._queue_table.itemSelectionChanged.connect(self._refresh_queue_buttons)
        self._queue_table.cellDoubleClicked.connect(self._on_queue_cell_double_clicked)
        self._add_node_group_button.clicked.connect(self._add_node_group)
        self._remove_node_group_button.clicked.connect(self._remove_node_group)
        self._node_table_shortcuts = bind_delete_shortcuts(
            self._node_table,
            self._remove_node_group,
            context=Qt.ShortcutContext.WidgetShortcut,
        )
        self._node_table.itemSelectionChanged.connect(self._refresh_node_buttons)
        self._edit_queue_template_button.clicked.connect(lambda: self._edit_queue_template())
        self._clear_queue_template_button.clicked.connect(self._clear_queue_template)
        self._update_defaults_button.clicked.connect(self._update_to_defaults)
        self._connect_defaults_notice()
        self._test_button.clicked.connect(self._test_connection)
        self._button_box.accepted.connect(self._accept_and_save)
        self._button_box.rejected.connect(self.reject)

    def _connect_defaults_notice(self) -> None:
        """Work the defaults notice out again whenever a cluster property is edited."""

        def refresh(*_args: object) -> None:
            self._refresh_defaults_notice()

        for edit in (
            self._hostname_edit,
            self._jump_hostname_edit,
            self._castep_exec_edit,
            self._keyword_shell_init_edit,
            self._submit_command_edit,
            self._queue_check_command_edit,
            self._cancel_command_edit,
            self._accounting_command_edit,
        ):
            edit.textChanged.connect(refresh)
        for spin in (self._port_spin, self._jump_port_spin, self._cores_per_node_spin):
            spin.valueChanged.connect(refresh)
        self._jump_enabled_check.toggled.connect(refresh)
        self._queue_system_combo.currentTextChanged.connect(refresh)
        self._default_queue_combo.currentTextChanged.connect(refresh)
        for table in (self._queue_table, self._node_table):
            table.itemChanged.connect(refresh)
            table.model().rowsInserted.connect(refresh)
            table.model().rowsRemoved.connect(refresh)

    # ---------------------------------------------------------- cluster list

    def configs(self) -> list[ClusterConfig]:
        return list(self._configs)

    def _populate_cluster_list(self, *, select: int | None = None) -> None:
        self._cluster_list.blockSignals(True)
        self._cluster_list.clear()
        for index, config in enumerate(self._configs):
            self._cluster_list.addItem(config.name or f"Cluster {index + 1}")
        if self._configs:
            target = 0 if select is None else max(0, min(select, len(self._configs) - 1))
            self._cluster_list.setCurrentRow(target)
        self._cluster_list.blockSignals(False)

        if not self._configs:
            self._add_cluster()

    def _selected_index(self) -> int:
        return self._cluster_list.currentRow()

    def _selected_config(self) -> ClusterConfig | None:
        index = self._selected_index()
        if index < 0 or index >= len(self._configs):
            return None
        return self._configs[index]

    def _select_cluster(self, name: str) -> bool:
        """Select the cluster called ``name``; return whether it exists."""

        matches = self._cluster_list.findItems(name, Qt.MatchFlag.MatchExactly)
        if not matches:
            return False
        self._cluster_list.setCurrentItem(matches[0])
        return True

    def _can_leave_loaded_cluster(self) -> bool:
        """Refuse to leave a cluster whose queue or node table has problems.

        Storing a table drops cells it cannot read, so the user fixes them
        first rather than losing them silently.
        """

        if not 0 <= self._loaded_index < len(self._configs):
            return True
        _queues, issues = self._queues_from_table()
        if issues:
            self._tabs.setCurrentWidget(self._queue_table.parentWidget())
            QMessageBox.warning(
                self,
                "Invalid queue settings",
                "Fix these queue settings first:\n" + "\n".join(f"- {issue}" for issue in issues),
            )
            return False
        _groups, issues = self._node_groups_from_table()
        if issues:
            self._tabs.setCurrentWidget(self._node_table.parentWidget())
            QMessageBox.warning(
                self,
                "Invalid node settings",
                "Fix these node settings first:\n" + "\n".join(f"- {issue}" for issue in issues),
            )
            return False
        return True

    def _on_cluster_selection_changed(self) -> None:
        if not self._can_leave_loaded_cluster():
            self._cluster_list.blockSignals(True)
            self._cluster_list.setCurrentRow(self._loaded_index)
            self._cluster_list.blockSignals(False)
            return
        self._store_loaded_config()
        self._load_selected_config()

    def _store_loaded_config(self) -> None:
        """Keep the form's edits on the cluster they were made to."""

        index = self._loaded_index
        if index < 0 or index >= len(self._configs):
            return
        previous_name = self._configs[index].name
        updated = self._config_from_form(self._configs[index])
        self._configs[index] = updated
        if updated.name != previous_name and previous_name in self._builtin_templates:
            self._builtin_templates[updated.name] = self._builtin_templates.pop(previous_name)
        item = self._cluster_list.item(index)
        if item is not None:
            item.setText(updated.name or f"Cluster {index + 1}")

    def _rename_selected_list_item(self, text: str) -> None:
        item = self._cluster_list.currentItem()
        if item is not None:
            item.setText(text.strip() or f"Cluster {self._selected_index() + 1}")

    def _unique_name(self, base: str) -> str:
        existing = {config.name.casefold() for config in self._configs}
        if base.casefold() not in existing:
            return base
        counter = 2
        while f"{base} {counter}".casefold() in existing:
            counter += 1
        return f"{base} {counter}"

    def _add_cluster(self) -> None:
        if not self._can_leave_loaded_cluster():
            return
        self._store_loaded_config()
        existing = {config.name for config in self._configs}
        counter = 1
        while f"Cluster {counter}" in existing:
            counter += 1
        self._configs.append(_new_cluster_config(f"Cluster {counter}"))
        self._loaded_index = -1
        self._populate_cluster_list(select=len(self._configs) - 1)
        self._load_selected_config()
        self._tabs.setCurrentIndex(0)
        self._name_edit.setFocus()
        self._name_edit.selectAll()

    def _duplicate_cluster(self) -> None:
        if not self._can_leave_loaded_cluster():
            return
        self._store_loaded_config()
        config = self._selected_config()
        if config is None:
            return
        copy = replace(config, name=self._unique_name(f"{config.name} copy"))
        if config.name in self._builtin_templates:
            self._builtin_templates[copy.name] = self._builtin_templates[config.name]
        index = self._selected_index() + 1
        self._configs.insert(index, copy)
        self._loaded_index = -1
        self._populate_cluster_list(select=index)
        self._load_selected_config()

    def _remove_cluster(self) -> None:
        index = self._selected_index()
        if index < 0 or index >= len(self._configs):
            return
        name = self._name_edit.text().strip() or self._configs[index].name
        if not workflow_table_utils.confirm_destructive(
            self,
            "Remove cluster",
            f"Remove the cluster '{name}'?",
            "Its settings are deleted when you press OK. Jobs already submitted to it keep running.",
        ):
            return
        self._configs.pop(index)
        self._loaded_index = -1
        self._populate_cluster_list(select=index)
        self._load_selected_config()

    # ------------------------------------------------------------- form state

    def _load_selected_config(self) -> None:
        self._loading_form = True
        config = self._selected_config()
        self._loaded_index = self._selected_index() if config is not None else -1
        if config is None:
            config = _new_cluster_config("")
        self._name_edit.setText(config.name)
        self._hostname_edit.setText(config.hostname)
        self._port_spin.setValue(int(config.port))
        self._username_edit.setText(config.username)
        self._set_auth_method(self._auth_combo, config.auth_method)
        self._key_path_edit.setText(config.key_path)
        self._jump_enabled_check.setChecked(config.jump_host_enabled)
        self._jump_hostname_edit.setText(config.jump_hostname)
        self._jump_port_spin.setValue(int(config.jump_port))
        self._jump_username_edit.setText(config.jump_username)
        self._set_auth_method(self._jump_auth_combo, config.jump_auth_method)
        self._jump_key_path_edit.setText(config.jump_key_path)
        self._keychain_check.setChecked(config.use_macos_keychain_passwords)
        self._working_dir_edit.setText(config.default_working_directory)
        self._queue_system_combo.setCurrentText(config.queue_system.upper())
        self._cores_per_node_spin.setValue(int(config.cores_per_node))
        self._walltime_edit.setText(config.default_walltime)
        if is_builtin_template(config.template_script_path):
            self._builtin_templates[config.name] = config.template_script_path
        self._builtin_template = self._builtin_templates.get(config.name, "")
        self._template_text = config.template_script_text
        self._set_template_path(config.template_script_path)
        self._castep_exec_edit.setText(config.castep_executable)
        self._default_memory_spin.setValue(
            7.5 if config.default_memory_gb is None else float(config.default_memory_gb)
        )
        self._apply_default_mem_per_cpu(config.default_mem_per_cpu_gb)
        self._submit_command_edit.setText(config.submit_command_path)
        self._queue_check_command_edit.setText(config.queue_check_command_path)
        self._cancel_command_edit.setText(config.cancel_command_path)
        self._accounting_command_edit.setText(config.accounting_command_path)
        self._set_keyword_mode(config.keyword_execution_mode)
        self._keyword_shell_init_edit.setText(config.keyword_shell_init)
        self._load_queues(config)
        self._load_node_groups(config)
        self._last_username = config.username
        self._refresh_auth_controls()
        self._refresh_jump_host_controls()
        self._refresh_keychain_controls()
        self._refresh_scheduler_controls()
        self._loading_form = False
        self._refresh_defaults_notice()

    def _set_template_path(self, path: str) -> None:
        self._template_path = path.strip()
        self._refresh_name_dependent_controls()

    def _use_builtin_template(self) -> None:
        """Go back to the built-in template: no file and no template text."""

        if not self._confirm_discarding_template_text("Use built-in", "Use built-in"):
            return
        self._template_text = ""
        self._set_template_path(self._builtin_template)

    def _use_template_file(self) -> None:
        """Discard the template text, so the template file it was written over is used."""

        if not self._confirm_discarding_template_text(
            "Use template file",
            "Use template file",
            f"The profile uses the template file {self._template_path} again.",
        ):
            return
        self._template_text = ""
        self._refresh_name_dependent_controls()

    def _confirm_discarding_template_text(self, title: str, action: str, then: str = "") -> bool:
        """Ask before template text is cleared or replaced; no text needs no question."""

        if not self._template_text.strip():
            return True
        return workflow_table_utils.confirm_destructive(
            self,
            title,
            "Discard the template text?",
            " ".join(
                part
                for part in (
                    then,
                    "The profile's custom template text is discarded and cannot be restored.",
                )
                if part
            ),
            accept_label=action,
        )

    def _template_editor(
        self, *, text: str, starting_text: str, queue_name: str | None, reset_label: str
    ) -> TemplateEditorDialog:
        """The template editor, previewing the profile as the form shows it."""

        config = self._config_from_form(
            self._selected_config() or _new_cluster_config(self._name_edit.text().strip())
        )
        return TemplateEditorDialog(
            text=text,
            starting_text=starting_text,
            config=config,
            settings=self._settings,
            queue_name=queue_name,
            reset_label=reset_label,
            parent=self,
        )

    def _builtin_template_text(self) -> str:
        return builtin_template_text(
            self._template_path, cluster_name=self._name_edit.text().strip()
        )

    def _edit_template_text(self) -> None:
        """Edit the profile's template text, starting from its built-in without any."""

        dialog = self._template_editor(
            text=self._template_text,
            starting_text=self._builtin_template_text(),
            queue_name=None,
            reset_label="Reset to built-in",
        )
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self._template_text = dialog.stored_text()
                self._refresh_name_dependent_controls()
        finally:
            dialog.deleteLater()

    def _refresh_name_dependent_controls(self) -> None:
        """Keep the username prompt and the built-in template's name with the cluster's."""

        name = self._name_edit.text().strip()
        self._username_edit.setPlaceholderText(f"your {name} username" if name else "your username")
        text = self._template_text
        self._template_name_label.setText(
            template_display_name(self._template_path, cluster_name=name, template_script_text=text)
        )
        custom_file = bool(self._template_path) and not is_builtin_template(self._template_path)
        self._template_name_label.setToolTip(
            self._template_path if custom_file and not text.strip() else ""
        )
        self._template_builtin_button.setEnabled(custom_file or bool(text.strip()))
        self._template_file_button.setVisible(custom_file and bool(text.strip()))
        # The name decides whether the profile is a built-in one.
        self._refresh_defaults_notice()

    def _refresh_defaults_notice(self) -> None:
        """Show how a built-in profile, as the form shows it, differs from its preset."""

        if self._loading_form:
            return
        config = self._config_from_form(self._selected_config() or _new_cluster_config(""))
        differences = builtin_profile_differences(config)
        preset = builtin_cluster(config.name)
        if not differences or preset is None:
            self._defaults_notice.setVisible(False)
            return
        heading = (
            f"This profile differs from MuFinder's current defaults for {preset.name} "
            f"in {plural(len(differences), 'setting')}:"
        )
        lines = [difference.text() for difference in differences]
        self._defaults_heading.setText(heading)
        self._defaults_list.setText("\n".join(lines))
        self._update_defaults_button.setAccessibleDescription(" ".join([heading, *lines]))
        self._defaults_notice.setVisible(True)
        self._fit_defaults_list()

    def _fit_defaults_list(self) -> None:
        """Fit up to ``_DEFAULTS_LIST_LINES`` lines, wrapped ones included; more scroll."""

        if self._defaults_notice.isHidden():
            return
        # Until the dialog is shown its layout has not run, so the viewport's
        # width means nothing yet; the tabs below it ask for their width.
        if self.isVisible():
            width = self._defaults_scroll.width()
        else:
            width = self._tabs.sizeHint().width()
        margins = self._defaults_scroll.viewportMargins()
        frame = 2 * self._defaults_scroll.frameWidth()
        width = max(1, width - margins.left() - margins.right() - frame)
        metrics = self._defaults_list.fontMetrics()
        content = metrics.boundingRect(
            QRect(0, 0, width, 1 << 20),
            int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
            self._defaults_list.text(),
        ).height()
        cap = metrics.lineSpacing() * _DEFAULTS_LIST_LINES
        if content > cap:
            # The scroll bar takes its width from the text, which may wrap more.
            width = max(1, width - self._defaults_scroll.verticalScrollBar().sizeHint().width())
            content = metrics.boundingRect(
                QRect(0, 0, width, 1 << 20),
                int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
                self._defaults_list.text(),
            ).height()
        self._defaults_list.setFixedSize(width, content)
        self._defaults_scroll.setFixedHeight(
            min(content, cap) + margins.top() + margins.bottom() + frame
        )
        # Measured again now, not from a size cached before this height was set,
        # so the dialog does not open taller than it needs.
        self._defaults_text_column.invalidate()

    def resizeEvent(self, event) -> None:  # noqa: ANN001, N802
        super().resizeEvent(event)
        # The list wraps to the new width, so it may need more or fewer lines.
        self._fit_defaults_list()

    def showEvent(self, event) -> None:  # noqa: ANN001, N802
        super().showEvent(event)
        self._fit_defaults_list()

    def _update_to_defaults(self) -> None:
        """Give the shown built-in profile its preset's cluster properties, once confirmed.

        The form changes, as for any other edit: OK saves it and Cancel drops it.
        """

        index = self._selected_index()
        if not 0 <= index < len(self._configs):
            return
        stored = self._configs[index]
        # Offered whenever the notice shows, a queue system switched in the form included.
        if not builtin_profile_differences(self._config_from_form(stored)):
            return
        config = self._config_for_update(stored)
        preset = builtin_cluster(config.name)
        if preset is None:
            return
        if not workflow_table_utils.confirm_destructive(
            self,
            "Update to defaults",
            f"Update this profile to MuFinder's current defaults for {preset.name}?",
            self._update_detail(config),
            accept_label="Update to defaults",
        ):
            return
        self._configs[index] = with_builtin_cluster_properties(config)
        self._load_selected_config()
        self._tabs.setFocus(Qt.FocusReason.OtherFocusReason)

    def _config_for_update(self, stored: ClusterConfig) -> ClusterConfig:
        """The profile as the form shows it, with the user's own requests as made.

        The walltime is read as typed, without the fill a SLURM profile gets on
        saving. A queue system switched in the form but not yet saved fills the
        memory field of the new scheduler with a starting value, not a request,
        so the update starts from the stored queue system and the memory its
        own field holds, as the user left it (hidden while the other scheduler
        is shown).
        """

        config = replace(
            self._config_from_form(stored), default_walltime=self._walltime_edit.text().strip()
        )
        if config.queue_system.strip().upper() == stored.queue_system.strip().upper():
            return config
        stored_is_slurm = stored.queue_system.strip().upper() == "SLURM"
        request = (
            float(self._default_mem_per_cpu_edit.value())
            if self._default_mem_per_cpu_check.isChecked()
            else None
        )
        return replace(
            config,
            queue_system=stored.queue_system,
            default_mem_per_cpu_gb=request if stored_is_slurm else None,
            default_memory_gb=None if stored_is_slurm else float(self._default_memory_spin.value()),
        )

    def _update_detail(self, config: ClusterConfig) -> str:
        """What updating ``config`` changes beyond the lines listed, in a few sentences."""

        sentences = ["The settings listed take the default values, saved when you press OK."]
        lost = content_lost_by_update(config)
        if lost:
            sentences.append(lost)
        change = queue_system_change(config)
        if change is not None:
            sentences.append(f"The queue system changes from {change[0]} to {change[1]}.")
            moved = moved_memory_request(config)
            if moved is not None:
                amount, system = moved
                field = (
                    self._default_mem_per_cpu_check.text()
                    if system == "SLURM"
                    else self._default_memory_label.text()
                )
                sentences.append(
                    f"The default memory request of {format(amount, 'g')} GB moves to '{field}'."
                )
            if change[1] == "SLURM" and not config.default_walltime.strip():
                sentences.append("A SLURM profile needs a default walltime: 01:00:00 is used.")
        sentences.append(
            "Usernames, sign-in methods, key paths, the working directory, walltime, memory "
            "and keyword generation are otherwise kept."
        )
        return " ".join(sentences)

    def _set_keyword_mode(self, mode: str) -> None:
        index = self._keyword_mode_combo.findData(mode.strip().lower())
        self._keyword_mode_combo.setCurrentIndex(index if index >= 0 else 0)

    def _apply_default_mem_per_cpu(self, mem_per_cpu_gb: float | None) -> None:
        """Seed the default per-CPU memory row, treating ``None`` as "no request"."""

        enabled = mem_per_cpu_gb is not None and float(mem_per_cpu_gb) > 0
        self._default_mem_per_cpu_check.setChecked(enabled)
        self._default_mem_per_cpu_edit.setValue(
            float(mem_per_cpu_gb) if enabled else _DEFAULT_MEM_PER_CPU_GB
        )
        self._default_mem_per_cpu_edit.setEnabled(enabled)

    def _maybe_sync_working_dir_for_username(self) -> None:
        old_username = self._last_username.strip()
        new_username = self._username_edit.text().strip()
        self._last_username = new_username

        if not old_username or not new_username or old_username == new_username:
            return

        working_dir = self._working_dir_edit.text().strip()
        expected_prefix = f"/work4/isis/{old_username}"
        if not working_dir.startswith(expected_prefix):
            return

        answer = workflow_table_utils.confirm_choice(
            self,
            "Update working directory?",
            "The username changed. Update the default working directory to match it?",
            [("update", "Update directory"), ("keep", "Keep directory")],
            default="update",
            escape="keep",
        )
        if answer != "update":
            return

        suffix = working_dir[len(expected_prefix) :]
        self._working_dir_edit.setText(f"/work4/isis/{new_username}{suffix}")

    def _refresh_auth_controls(self) -> None:
        key_enabled = self._auth_combo.currentData() == "key"
        self._key_path_edit.setEnabled(key_enabled)
        self._key_browse_button.setEnabled(key_enabled)

    def _refresh_jump_host_controls(self) -> None:
        self._jump_fields.setVisible(self._jump_enabled_check.isChecked())
        key_enabled = self._jump_auth_combo.currentData() == "key"
        self._jump_key_path_edit.setEnabled(key_enabled)
        self._jump_key_browse_button.setEnabled(key_enabled)

    def _refresh_keychain_controls(self) -> None:
        eligible = self._keychain_is_available_for_form()
        self._keychain_row.setVisible(eligible)
        self._keychain_check.setEnabled(eligible)
        self._keychain_help_button.setEnabled(eligible)
        if not eligible:
            self._keychain_check.setChecked(False)

    def _keychain_is_available_for_form(self) -> bool:
        return is_glamdring_keychain_supported(
            ClusterConfig(
                name=self._name_edit.text().strip() or "Redwood",
                hostname=self._hostname_edit.text().strip(),
                port=self._port_spin.value(),
                username=self._username_edit.text().strip(),
                auth_method=str(self._auth_combo.currentData()),
                jump_host_enabled=self._jump_enabled_check.isChecked(),
                jump_hostname=self._jump_hostname_edit.text().strip(),
                jump_port=self._jump_port_spin.value(),
                jump_username=self._jump_username_edit.text().strip(),
                jump_auth_method=str(self._jump_auth_combo.currentData()),
            )
        )

    def _is_addqueue_form(self) -> bool:
        return self._queue_system_combo.currentText().strip().lower() == "addqueue"

    def _refresh_scheduler_controls(self) -> None:
        is_addqueue = self._is_addqueue_form()
        is_slurm = self._queue_system_combo.currentText().strip().lower() == "slurm"
        self._template_label.setVisible(is_slurm)
        self._template_path_row.setVisible(is_slurm)
        self._default_memory_label.setVisible(is_addqueue)
        self._default_memory_spin.setVisible(is_addqueue)
        self._default_mem_per_cpu_check.setVisible(is_slurm)
        self._default_mem_per_cpu_edit.setVisible(is_slurm)
        self._walltime_edit.setPlaceholderText("Optional (HH:MM:SS)" if is_addqueue else "HH:MM:SS")
        memory_header = self._queue_table.horizontalHeaderItem(_QUEUE_MEMORY_COLUMN)
        if memory_header is not None:
            memory_header.setText(ADDQUEUE_MEMORY_FIELD if is_addqueue else SLURM_MEMORY_FIELD)
            memory_header.setToolTip(
                "Memory per core passed to addqueue -m on this queue."
                if is_addqueue
                else "#SBATCH --mem-per-cpu request on this queue."
            )
        # addqueue submits without a job script, so there is no template to override.
        self._queue_table.setColumnHidden(_QUEUE_TEMPLATE_COLUMN, not is_slurm)
        self._edit_queue_template_button.setVisible(is_slurm)
        self._clear_queue_template_button.setVisible(is_slurm)

    # ------------------------------------------------------------------ queues

    def _load_queues(self, config: ClusterConfig) -> None:
        """Show the profile's queues; a single-queue profile becomes one row."""

        queues = list(config.queues)
        if not queues and config.default_queue_name.strip():
            queues = [ClusterQueue(name=config.default_queue_name.strip())]
        self._queue_table.blockSignals(True)
        self._queue_table.setRowCount(0)
        for queue in queues:
            self._append_queue_row(queue)
        self._queue_table.blockSignals(False)
        self._refresh_default_queue_combo(config.default_queue_name.strip())
        self._refresh_queue_buttons()

    def _append_queue_row(self, queue: ClusterQueue) -> int:
        row = self._queue_table.rowCount()
        self._queue_table.insertRow(row)
        memory = (
            queue.default_memory_gb
            if queue.default_memory_gb is not None
            else queue.default_mem_per_cpu_gb
        )
        values = {
            _QUEUE_NAME_COLUMN: queue.name,
            _QUEUE_WALLTIME_COLUMN: queue.default_walltime,
            _QUEUE_MAX_WALLTIME_COLUMN: queue.max_walltime,
            _QUEUE_CORES_COLUMN: "" if queue.cores_per_node is None else str(queue.cores_per_node),
            _QUEUE_MEMORY_COLUMN: "" if memory is None else format(float(memory), "g"),
            _QUEUE_EXECUTABLE_COLUMN: queue.castep_executable,
            _QUEUE_TEMPLATE_COLUMN: queue.template_script_path,
        }
        for column, text in values.items():
            self._queue_table.setItem(row, column, QTableWidgetItem(text))
        self._set_queue_template_text(row, queue.template_script_text)
        return row

    def _set_queue_template_text(self, row: int, text: str) -> None:
        """Give queue ``row`` its own template text; ``""`` goes back to its file cell.

        The text rides on the name cell, so a rename or a round trip through
        the form keeps it. While there is text, the template cell names it
        and cannot be typed in, since the text wins over any file named
        there; the file it named is kept behind it.
        """

        self._queue_table.item(row, _QUEUE_NAME_COLUMN).setData(Qt.ItemDataRole.UserRole, text)
        template_item = self._queue_table.item(row, _QUEUE_TEMPLATE_COLUMN)
        stored_path = template_item.data(Qt.ItemDataRole.UserRole)
        had_text = isinstance(stored_path, str)
        blocked = self._queue_table.blockSignals(True)
        if text.strip():
            if not had_text:
                template_item.setData(Qt.ItemDataRole.UserRole, template_item.text())
            template_item.setText(CUSTOM_TEMPLATE_LABEL)
            template_item.setFlags(template_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            template_item.setToolTip(
                "This queue has its own template text. Double-click to edit it."
            )
        elif had_text:
            template_item.setText(stored_path)
            template_item.setData(Qt.ItemDataRole.UserRole, None)
            template_item.setFlags(template_item.flags() | Qt.ItemFlag.ItemIsEditable)
            template_item.setToolTip("")
        self._queue_table.blockSignals(blocked)
        self._refresh_queue_buttons()
        self._refresh_defaults_notice()

    def _selected_queue_row(self) -> int:
        rows = sorted({index.row() for index in self._queue_table.selectionModel().selectedRows()})
        return rows[0] if rows else -1

    def _on_queue_cell_double_clicked(self, row: int, column: int) -> None:
        if column == _QUEUE_TEMPLATE_COLUMN and self._queue_template_text(row).strip():
            self._edit_queue_template(row)

    def _edit_queue_template(self, row: int | None = None) -> None:
        """Edit a queue's own template text, starting from the profile's template."""

        row = self._selected_queue_row() if row is None else row
        if row < 0:
            return
        name = self._queue_cell(row, _QUEUE_NAME_COLUMN)
        profile_text = self._template_text if self._template_text.strip() else ""
        dialog = self._template_editor(
            text=self._queue_template_text(row),
            starting_text=profile_text or self._builtin_template_text(),
            queue_name=name,
            reset_label="Reset to profile template" if profile_text else "Reset to built-in",
        )
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self._set_queue_template_text(row, dialog.stored_text())
        finally:
            dialog.deleteLater()

    def _clear_queue_template(self) -> None:
        """Discard the selected queue's own template text, once confirmed."""

        row = self._selected_queue_row()
        if row < 0 or not self._queue_template_text(row).strip():
            return
        name = self._queue_cell(row, _QUEUE_NAME_COLUMN) or "this queue"
        path = self._queue_template_path(row)
        then = (
            f"The queue uses its template file {path} again."
            if path
            else "The queue uses the profile's template again."
        )
        if not workflow_table_utils.confirm_destructive(
            self,
            "Clear template text",
            f"Discard the template text of the queue '{name}'?",
            f"{then} Its text cannot be restored.",
            accept_label="Clear template text",
        ):
            return
        self._set_queue_template_text(row, "")

    def _queue_cell(self, row: int, column: int) -> str:
        item = self._queue_table.item(row, column)
        return item.text().strip() if item is not None else ""

    def _queue_template_path(self, row: int) -> str:
        """The queue's template file; a cell naming template text keeps the stored path."""

        if self._queue_template_text(row).strip():
            item = self._queue_table.item(row, _QUEUE_TEMPLATE_COLUMN)
            path = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
            return path if isinstance(path, str) else ""
        return self._queue_cell(row, _QUEUE_TEMPLATE_COLUMN)

    def _queue_template_text(self, row: int) -> str:
        item = self._queue_table.item(row, _QUEUE_NAME_COLUMN)
        text = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        return text if isinstance(text, str) else ""

    def _queue_names_in_table(self) -> list[str]:
        names: list[str] = []
        for row in range(self._queue_table.rowCount()):
            name = self._queue_cell(row, _QUEUE_NAME_COLUMN)
            if name and name not in names:
                names.append(name)
        return names

    def _refresh_default_queue_combo(self, preferred: str | None = None) -> None:
        current = self._default_queue_combo.currentText() if preferred is None else preferred
        names = self._queue_names_in_table()
        # Each row's name as the combo last saw it, so a rename can be followed.
        self._queue_row_names = [
            self._queue_cell(row, _QUEUE_NAME_COLUMN) for row in range(self._queue_table.rowCount())
        ]
        self._default_queue_combo.blockSignals(True)
        self._default_queue_combo.clear()
        self._default_queue_combo.addItems(names)
        if current in names:
            self._default_queue_combo.setCurrentText(current)
        self._default_queue_combo.setEnabled(bool(names))
        self._default_queue_combo.blockSignals(False)

    def _refresh_queue_buttons(self) -> None:
        row = self._selected_queue_row()
        self._remove_queue_button.setEnabled(row >= 0)
        self._edit_queue_template_button.setEnabled(row >= 0)
        self._clear_queue_template_button.setEnabled(
            row >= 0 and bool(self._queue_template_text(row).strip())
        )

    def _on_queue_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != _QUEUE_NAME_COLUMN:
            return
        row = item.row()
        previous = self._queue_row_names[row] if row < len(self._queue_row_names) else ""
        renamed_default = bool(previous) and previous == self._default_queue_combo.currentText()
        # Renaming the default queue keeps it the default under its new name.
        self._refresh_default_queue_combo(item.text().strip() if renamed_default else None)

    def _add_queue(self) -> None:
        existing = set(self._queue_names_in_table())
        counter = 1
        name = "queue"
        while name in existing:
            counter += 1
            name = f"queue{counter}"
        self._queue_table.blockSignals(True)
        row = self._append_queue_row(ClusterQueue(name=name))
        self._queue_table.blockSignals(False)
        self._refresh_default_queue_combo()
        self._queue_table.selectRow(row)
        self._queue_table.setCurrentCell(row, _QUEUE_NAME_COLUMN)
        self._queue_table.editItem(self._queue_table.item(row, _QUEUE_NAME_COLUMN))

    def _remove_queue(self) -> None:
        rows = sorted({index.row() for index in self._queue_table.selectionModel().selectedRows()})
        if not rows:
            return
        row = rows[0]
        name = self._queue_cell(row, _QUEUE_NAME_COLUMN) or "this queue"
        if not workflow_table_utils.confirm_destructive(
            self,
            "Remove queue",
            f"Remove the queue '{name}' from this cluster?",
        ):
            return
        self._queue_table.removeRow(row)
        self._refresh_default_queue_combo()
        self._refresh_queue_buttons()

    def _queues_from_table(self) -> tuple[tuple[ClusterQueue, ...], list[str]]:
        """Read the queue table into records, with the problems that block saving.

        The table only translates cells; ``queue_issues`` holds the rules. A
        number cell that does not parse is read as ``0`` so the rules report it
        as not positive.
        """

        is_addqueue = self._is_addqueue_form()
        queues: list[ClusterQueue] = []
        for row in range(self._queue_table.rowCount()):
            cores_text = self._queue_cell(row, _QUEUE_CORES_COLUMN)
            try:
                cores = int(cores_text) if cores_text else None
            except ValueError:
                cores = 0
            memory_text = self._queue_cell(row, _QUEUE_MEMORY_COLUMN)
            try:
                memory = float(memory_text) if memory_text else None
            except ValueError:
                memory = 0.0
            queues.append(
                ClusterQueue(
                    name=self._queue_cell(row, _QUEUE_NAME_COLUMN),
                    default_walltime=self._queue_cell(row, _QUEUE_WALLTIME_COLUMN),
                    max_walltime=self._queue_cell(row, _QUEUE_MAX_WALLTIME_COLUMN),
                    cores_per_node=cores,
                    default_memory_gb=memory if is_addqueue else None,
                    default_mem_per_cpu_gb=None if is_addqueue else memory,
                    castep_executable=self._queue_cell(row, _QUEUE_EXECUTABLE_COLUMN),
                    template_script_path="" if is_addqueue else self._queue_template_path(row),
                    template_script_text=self._queue_template_text(row),
                )
            )
        issues = queue_issues(queues, profile_walltime=self._walltime_edit.text().strip())
        return tuple(queues), issues

    # ------------------------------------------------------------------- nodes

    def _load_node_groups(self, config: ClusterConfig) -> None:
        self._node_table.setRowCount(0)
        for group in config.node_groups:
            self._append_node_row(group)
        self._refresh_node_buttons()

    def _append_node_row(self, group: ClusterNodeGroup) -> int:
        row = self._node_table.rowCount()
        self._node_table.insertRow(row)
        values = {
            _NODE_COUNT_COLUMN: str(group.count),
            _NODE_PROCESSES_COLUMN: str(group.processes),
            # repr round-trips the stored value; "g" would cut it to six digits.
            _NODE_MEMORY_COLUMN: "" if group.memory_gb is None else _plain_number(group.memory_gb),
        }
        for column, text in values.items():
            self._node_table.setItem(row, column, QTableWidgetItem(text))
        return row

    def _node_cell(self, row: int, column: int) -> str:
        item = self._node_table.item(row, column)
        return item.text().strip() if item is not None else ""

    def _selected_node_row(self) -> int:
        rows = sorted({index.row() for index in self._node_table.selectionModel().selectedRows()})
        return rows[0] if rows else -1

    def _refresh_node_buttons(self) -> None:
        self._remove_node_group_button.setEnabled(self._selected_node_row() >= 0)

    def _add_node_group(self) -> None:
        """Add a row for one node of the profile's cores per node, ready to edit."""

        row = self._append_node_row(
            ClusterNodeGroup(count=1, processes=self._cores_per_node_spin.value())
        )
        self._node_table.selectRow(row)
        self._node_table.setCurrentCell(row, _NODE_COUNT_COLUMN)
        self._node_table.editItem(self._node_table.item(row, _NODE_COUNT_COLUMN))

    def _remove_node_group(self) -> None:
        row = self._selected_node_row()
        if row < 0:
            return
        count = self._node_cell(row, _NODE_COUNT_COLUMN) or "?"
        processes = self._node_cell(row, _NODE_PROCESSES_COLUMN) or "?"
        if not workflow_table_utils.confirm_destructive(
            self,
            "Remove node group",
            f"Remove the group of {count} × {processes}-process nodes from this cluster?",
        ):
            return
        self._node_table.removeRow(row)
        self._refresh_node_buttons()

    def _node_groups_from_table(self) -> tuple[tuple[ClusterNodeGroup, ...], list[str]]:
        """Read the node table into records, with the problems that block saving.

        The table only translates cells; ``node_group_issues`` holds the rules.
        A number cell that does not parse, or a blank count, is read as ``0``
        so the rules report it; a blank memory is not known.
        """

        groups: list[ClusterNodeGroup] = []
        for row in range(self._node_table.rowCount()):
            numbers: list[int] = []
            for column in (_NODE_COUNT_COLUMN, _NODE_PROCESSES_COLUMN):
                try:
                    numbers.append(int(self._node_cell(row, column)))
                except ValueError:
                    numbers.append(0)
            memory_text = self._node_cell(row, _NODE_MEMORY_COLUMN)
            try:
                memory = float(memory_text) if memory_text else None
            except ValueError:
                memory = 0.0
            groups.append(
                ClusterNodeGroup(count=numbers[0], processes=numbers[1], memory_gb=memory)
            )
        return tuple(groups), node_group_issues(groups)

    # ------------------------------------------------------------- utilities

    def _browse_key_path(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select SSH private key", str(Path.home()), "All files (*)"
        )
        if path:
            self._key_path_edit.setText(path)

    def _browse_jump_key_path(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select jump-host SSH private key", str(Path.home()), "All files (*)"
        )
        if path:
            self._jump_key_path_edit.setText(path)

    def _browse_template_path(self) -> None:
        if not self._confirm_discarding_template_text("Use custom file", "Use custom file"):
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select submission template",
            str(Path.home()),
            "Shell scripts (*.sh);;All files (*)",
        )
        if path:
            # A file is the template only without template text, which wins.
            self._template_text = ""
            self._set_template_path(path)

    def _show_keychain_help(self) -> None:
        config = self._updated_selected_config()
        if config is None:
            return
        box = workflow_table_utils.make_message_box_resizable(QMessageBox(self))
        box.setWindowTitle(f"{credential_store_for_display().sentence_name} setup")
        box.setIcon(QMessageBox.Icon.Information)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        box.setText(keychain_setup_help(config))
        box.setDefaultButton(box.addButton(QMessageBox.StandardButton.Ok))
        box.exec()

    def _config_from_form(self, existing: ClusterConfig) -> ClusterConfig:
        queue_system = self._queue_system_combo.currentText().strip() or "SLURM"
        is_addqueue = queue_system.lower() == "addqueue"
        walltime = self._walltime_edit.text().strip()
        if not is_addqueue and not walltime:
            walltime = "01:00:00"
        default_memory_gb: float | None = (
            float(self._default_memory_spin.value()) if is_addqueue else None
        )
        if queue_system.lower() == "slurm" and self._default_mem_per_cpu_check.isChecked():
            default_mem_per_cpu_gb: float | None = float(self._default_mem_per_cpu_edit.value())
        else:
            default_mem_per_cpu_gb = None
        queues, _issues = self._queues_from_table()
        default_queue_name = self._default_queue_combo.currentText().strip() if queues else ""
        node_groups, _node_issues = self._node_groups_from_table()

        return replace(
            existing,
            name=self._name_edit.text().strip(),
            hostname=self._hostname_edit.text().strip(),
            port=self._port_spin.value(),
            username=self._username_edit.text().strip(),
            auth_method=str(self._auth_combo.currentData()),
            key_path=self._key_path_edit.text().strip(),
            jump_host_enabled=self._jump_enabled_check.isChecked(),
            jump_hostname=self._jump_hostname_edit.text().strip(),
            jump_port=self._jump_port_spin.value(),
            jump_username=self._jump_username_edit.text().strip(),
            jump_auth_method=str(self._jump_auth_combo.currentData()),
            jump_key_path=self._jump_key_path_edit.text().strip(),
            use_macos_keychain_passwords=self._keychain_check.isChecked()
            and self._keychain_is_available_for_form(),
            default_working_directory=self._working_dir_edit.text().strip(),
            queue_system=queue_system,
            cores_per_node=self._cores_per_node_spin.value(),
            default_walltime=walltime,
            template_script_path=self._template_path,
            template_script_text=self._template_text,
            castep_executable=self._castep_exec_edit.text().strip() or "castep.mpi",
            default_queue_name=default_queue_name,
            default_memory_gb=default_memory_gb,
            default_mem_per_cpu_gb=default_mem_per_cpu_gb,
            submit_command_path=self._submit_command_edit.text().strip(),
            queue_check_command_path=self._queue_check_command_edit.text().strip(),
            cancel_command_path=self._cancel_command_edit.text().strip(),
            accounting_command_path=self._accounting_command_edit.text().strip(),
            keyword_execution_mode=str(self._keyword_mode_combo.currentData() or "scheduler"),
            keyword_shell_init=self._keyword_shell_init_edit.text().strip(),
            queues=queues,
            node_groups=node_groups,
        )

    def _updated_selected_config(self) -> ClusterConfig | None:
        existing = self._selected_config()
        if existing is None:
            return None
        return self._config_from_form(existing)

    def _sync_selected_config_from_form(self) -> None:
        self._loaded_index = self._selected_index()
        self._store_loaded_config()

    def _test_connection(self) -> None:
        self._sync_selected_config_from_form()
        config = self._selected_config()
        if config is None:
            return
        if not config.hostname:
            QMessageBox.warning(
                self, "Missing hostname", "Enter a host name before testing the connection."
            )
            return
        if not config.username:
            QMessageBox.warning(
                self, "Missing username", "Enter a username before testing the connection."
            )
            return
        if config.jump_host_enabled and not config.jump_username:
            QMessageBox.warning(
                self,
                "Missing username",
                "Enter the jump host username before testing the connection.",
            )
            return

        credentials = prompt_for_cluster_credentials(self, config)
        if credentials is None:
            if uses_stored_passwords(config):
                return
            QMessageBox.warning(
                self, "Missing credentials", "Credentials are required for this connection."
            )
            return

        # The connect runs on a worker thread behind a cancellable progress
        # dialog: paramiko can block for over a minute against an unreachable
        # host and must never freeze the GUI. The factory and trust prompt are
        # passed from this module's namespace so tests can monkeypatch them.
        check = ClusterConnectionCheck(
            self,
            config,
            credentials,
            self._settings,
            title="Testing connection",
            connection_factory=SSHConnection,
            trust_prompt=lambda parent, cfg, exc: prompt_to_trust_host_key(parent, cfg, exc),
        )

        def _on_succeeded() -> None:
            QMessageBox.information(self, "Connection successful", "SSH connection test succeeded.")

        def _on_failed(exc: object) -> None:
            show_detailed_warning(
                self, "Connection failed", *format_cluster_connection_error(config, exc)
            )

        check.succeeded.connect(_on_succeeded)
        check.failed.connect(_on_failed)
        check.succeeded.connect(check.deleteLater)
        check.failed.connect(check.deleteLater)
        check.cancelled.connect(check.deleteLater)
        check.start()

    def _validate_configs(self) -> list[str]:
        issues: list[str] = []
        seen: set[str] = set()
        for config in self._configs:
            if not config.name:
                issues.append("Cluster name is required.")
                continue
            if config.name.casefold() in seen:
                issues.append(f"Duplicate cluster name: {config.name}")
            seen.add(config.name.casefold())
            if not config.hostname:
                issues.append(f"Cluster '{config.name}' is missing hostname.")
            if config.jump_host_enabled and not config.jump_hostname:
                issues.append(f"Cluster '{config.name}' is missing jump host name.")
            walltime_problem = walltime_issue(config.default_walltime)
            if walltime_problem:
                issues.append(f"Cluster '{config.name}': {walltime_problem}")
            if config.queue_system.strip().lower() == "slurm" and (
                config.template_script_text.strip()
            ):
                issues.extend(
                    f"Cluster '{config.name}' template text: {problem}"
                    for problem in validate_template_text(config.template_script_text)
                )
        return issues

    def _accept_and_save(self) -> None:
        self._sync_selected_config_from_form()
        # Only the cluster on screen can have queue or node problems: leaving
        # a cluster is refused until its tables are valid.
        _queues, queue_issues = self._queues_from_table()
        _groups, node_issues = self._node_groups_from_table()
        name = self._name_edit.text().strip() or "this cluster"
        issues = [
            *self._validate_configs(),
            *(f"Cluster '{name}': {issue}" for issue in (*queue_issues, *node_issues)),
        ]
        if issues:
            QMessageBox.warning(
                self, "Invalid cluster configuration", "\n".join(f"- {issue}" for issue in issues)
            )
            return

        save_cluster_configs(self._settings, self._configs)
        self.accept()
