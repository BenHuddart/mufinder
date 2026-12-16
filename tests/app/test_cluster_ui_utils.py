"""Tests for shared cluster UI helper functions."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import Qt

import mufinder.app.cluster_ui_utils as ui_module
from mufinder.app import workflow_table_utils
from mufinder.domain.cluster import ClusterConfig
import mufinder.services.keychain as keychain_module
from mufinder.services.keychain import KeychainCredentialError, KeychainCredentialIssue
from mufinder.services.ssh_client import (
    SSHCredentials,
    SSHAuthenticationError,
    SSHHostKeyMismatchError,
    SSHProtocolBannerError,
    SSHTransportError,
    SSHUnknownHostKeyError,
)


def _config(*, auth_method: str = "key") -> ClusterConfig:
    return ClusterConfig(
        name="Redwood",
        hostname="glamdring.physics.ox.ac.uk",
        port=22,
        username="alice",
        auth_method=auth_method,
    )


def _jump_config() -> ClusterConfig:
    return ClusterConfig(
        name="Redwood",
        hostname="glamdring.physics.ox.ac.uk",
        username="glam-user",
        auth_method="password",
        jump_host_enabled=True,
        jump_hostname="bastion.physics.ox.ac.uk",
        jump_username="phys-user",
        jump_auth_method="password",
    )


def _keychain_config() -> ClusterConfig:
    return ClusterConfig(
        name="Redwood",
        hostname="glamdring.physics.ox.ac.uk",
        username="glam-user",
        auth_method="password",
        jump_host_enabled=True,
        jump_hostname="bastion.physics.ox.ac.uk",
        jump_username="phys-user",
        jump_auth_method="password",
        use_macos_keychain_passwords=True,
    )


class _FakeBox:
    """Records what :func:`show_detailed_warning` puts in its message box."""

    shown: dict[str, object] = {}

    class Icon:
        Warning = "warning"

    def __init__(self, parent) -> None:
        _FakeBox.shown = {"parent": parent}

    def setSizeGripEnabled(self, enabled: bool) -> None:  # noqa: N802 - Qt API
        self.shown["size_grip"] = enabled

    def setWindowFlag(self, flag, enabled: bool) -> None:  # noqa: N802 - Qt API
        self.shown["window_flag"] = (flag, enabled)

    def setIcon(self, icon) -> None:  # noqa: N802 - Qt API
        self.shown["icon"] = icon

    def setWindowTitle(self, title: str) -> None:  # noqa: N802 - Qt API
        self.shown["title"] = title

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self.shown["summary"] = text

    def setInformativeText(self, text: str) -> None:  # noqa: N802 - Qt API
        self.shown["checks"] = text

    def setDetailedText(self, text: str) -> None:  # noqa: N802 - Qt API
        self.shown["details"] = text

    def exec(self) -> int:
        self.shown["executed"] = True
        return 0


@pytest.mark.parametrize(
    ("checks", "details", "expected_checks", "expected_details"),
    [
        ((), None, None, None),
        (("Check VPN.", "Try again."), "raw\nerror", "• Check VPN.\n• Try again.", "raw\nerror"),
        ((), "  \n", None, None),
    ],
)
def test_show_detailed_warning_shows_summary_checks_and_collapsed_details(
    monkeypatch, checks, details, expected_checks, expected_details
) -> None:
    monkeypatch.setattr(ui_module, "QMessageBox", _FakeBox)

    ui_module.show_detailed_warning("parent", "Title", " Summary.\n\nMore. ", checks, details)

    shown = _FakeBox.shown
    assert shown["title"] == "Title"
    # The summary is shown whole, never cut to its first line.
    assert shown["summary"] == "Summary.\n\nMore."
    assert shown.get("checks") == expected_checks
    assert shown.get("details") == expected_details
    assert shown["size_grip"] is True
    assert shown["window_flag"] == (Qt.WindowType.MSWindowsFixedSizeDialogHint, False)
    assert shown["executed"] is True


def _unknown_host_key() -> SSHUnknownHostKeyError:
    return SSHUnknownHostKeyError(
        hostname="glamdring.physics.ox.ac.uk",
        port=22,
        algorithm="ssh-ed25519",
        fingerprint_sha256="SHA256:new",
        key_base64="AAA",
    )


def _host_key_mismatch() -> SSHHostKeyMismatchError:
    return SSHHostKeyMismatchError(
        hostname="glamdring.physics.ox.ac.uk",
        port=22,
        expected_algorithm="ssh-ed25519",
        expected_fingerprint_sha256="SHA256:old",
        presented_algorithm="ssh-rsa",
        presented_fingerprint_sha256="SHA256:new",
    )


@pytest.mark.parametrize(
    ("auth_method", "exc", "summary", "checks"),
    [
        (
            "key",
            _unknown_host_key(),
            "The SSH host key for glamdring.physics.ox.ac.uk:22 is not trusted yet.\n\n"
            "Fingerprint: SHA256:new\nAlgorithm: ssh-ed25519",
            (
                "Trust it only if it matches the cluster documentation or a fingerprint from "
                "your system administrator.",
            ),
        ),
        (
            "key",
            _host_key_mismatch(),
            "The SSH host key for glamdring.physics.ox.ac.uk:22 does not match the key "
            "previously trusted. This can indicate a real server change or a security "
            "problem.\n\nStored: SHA256:old (ssh-ed25519)\nPresented: SHA256:new (ssh-rsa)",
            ("Verify the new fingerprint with the cluster administrators before trusting it.",),
        ),
        (
            "password",
            SSHAuthenticationError("bad password"),
            "Authentication failed for alice@glamdring.physics.ox.ac.uk.",
            ("Check the username and password in Setup > HPC clusters.",),
        ),
        (
            "key",
            SSHAuthenticationError("bad key"),
            "Authentication failed for alice@glamdring.physics.ox.ac.uk.",
            ("Check the username, SSH key path and key passphrase in Setup > HPC clusters.",),
        ),
        (
            "key",
            SSHProtocolBannerError(
                hostname="glamdring.physics.ox.ac.uk",
                port=22,
                details="Error reading SSH protocol banner",
            ),
            "glamdring.physics.ox.ac.uk:22 accepted the connection but is not answering as "
            "an SSH server.",
            (
                "Check the cluster hostname and SSH port in Setup > HPC clusters.",
                "Check VPN or network access.",
                "Try again: the login node may have closed the connection under load.",
            ),
        ),
        (
            "key",
            SSHTransportError("network down"),
            "Could not establish an SSH session to glamdring.physics.ox.ac.uk:22.",
            (
                "Check VPN or network access.",
                "Check the hostname, port and proxy settings in Setup > HPC clusters.",
                "Check that the cluster's SSH service is available.",
            ),
        ),
        ("key", RuntimeError("socket closed"), "Could not connect to Redwood.", ()),
    ],
)
def test_format_cluster_connection_error_by_kind(auth_method, exc, summary, checks) -> None:
    warning = ui_module.format_cluster_connection_error(_config(auth_method=auth_method), exc)

    assert warning.summary == summary
    assert warning.checks == checks
    assert len(warning.checks) <= 3
    # The raw error never leads the message, and is kept whole under Details.
    assert warning.details == str(exc).strip()
    assert not warning.summary.startswith(str(exc).strip())


def test_no_message_fills_its_second_line_with_open_details() -> None:
    """Qt's Show Details… button says it already; a message says what to do instead."""

    source = Path(ui_module.__file__).resolve().parents[1]
    offenders = [
        str(path.relative_to(source))
        for path in source.rglob("*.py")
        if "Open Details to" in path.read_text(encoding="utf-8")
    ]

    assert offenders == []


def test_connection_failures_warning_keeps_each_summary_on_screen() -> None:
    mismatch = ui_module.format_cluster_connection_error(_config(), _host_key_mismatch())
    transport = ui_module.format_cluster_connection_error(
        _config(), SSHTransportError("network down")
    )
    lost = ui_module.WarningText("No credentials were entered for SCARF.", ("Enter them.",))

    assert ui_module.connection_failures_warning([("Redwood", mismatch)]) == mismatch
    combined = ui_module.connection_failures_warning(
        [("Redwood", mismatch), ("Glamdring", transport), ("SCARF", lost)]
    )

    assert combined.summary.startswith("Could not connect to 3 clusters.\n\n")
    assert f"Redwood: {mismatch.summary}" in combined.summary
    assert "Presented: SHA256:new (ssh-rsa)" in combined.summary
    assert combined.checks == mismatch.checks + transport.checks + ("Enter them.",)
    assert (
        combined.details
        == "Redwood:\nSSH host key mismatch for glamdring.physics.ox.ac.uk:22.\n\nGlamdring:\nnetwork down"
    )


def test_prompt_for_cluster_credentials_collects_jump_then_target(monkeypatch) -> None:
    prompts: list[str] = []
    responses = [("phys-secret", True), ("glam-secret", True)]

    def _fake_get_text(_parent, title, prompt, _mode):
        prompts.append(f"{title}: {prompt}")
        return responses.pop(0)

    monkeypatch.setattr(ui_module.QInputDialog, "getText", _fake_get_text)

    credentials = ui_module.prompt_for_cluster_credentials(None, _jump_config())

    assert credentials is not None
    assert credentials.jump_secret == "phys-secret"
    assert credentials.target_secret == "glam-secret"
    assert "Jump host password" in prompts[0]
    assert "Physics/bastion password" in prompts[0]
    assert "Redwood password" in prompts[1]


def test_prompt_for_cluster_credentials_can_skip_optional_key_prompt(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        ui_module.QInputDialog,
        "getText",
        lambda *_args, **_kwargs: calls.append("prompt") or ("", False),
    )

    credentials = ui_module.prompt_for_cluster_credentials(
        None,
        _config(auth_method="key"),
        prompt_optional_key=False,
    )

    assert credentials is not None
    assert credentials.target_secret is None
    assert calls == []


def test_prompt_for_cluster_credentials_uses_keychain_without_prompting(monkeypatch) -> None:
    prompts: list[str] = []
    monkeypatch.setattr(
        ui_module.QInputDialog,
        "getText",
        lambda *_args, **_kwargs: prompts.append("prompt") or ("", False),
    )
    monkeypatch.setattr(
        ui_module,
        "is_glamdring_keychain_supported",
        lambda _config: True,
    )
    monkeypatch.setattr(
        ui_module,
        "load_keychain_credentials",
        lambda _config: SSHCredentials(target_secret="glam-secret", jump_secret="physics-secret"),
    )

    credentials = ui_module.prompt_for_cluster_credentials(None, _keychain_config())

    assert credentials == SSHCredentials(target_secret="glam-secret", jump_secret="physics-secret")
    assert prompts == []


def test_prompt_for_cluster_credentials_reports_missing_keychain_entry(monkeypatch) -> None:
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(keychain_module.sys, "platform", "darwin")

    def _raise_missing(_config):
        raise KeychainCredentialError(
            [
                KeychainCredentialIssue(
                    endpoint="jump",
                    service="bastion",
                    account="phys-user",
                    command="security add-generic-password -a phys-user -s bastion -w",
                )
            ]
        )

    monkeypatch.setattr(ui_module, "is_glamdring_keychain_supported", lambda _config: True)
    monkeypatch.setattr(ui_module, "load_keychain_credentials", _raise_missing)
    monkeypatch.setattr(
        ui_module,
        "show_detailed_warning",
        lambda _parent, title, _summary, _checks, details: warnings.append((title, details)),
    )

    credentials = ui_module.prompt_for_cluster_credentials(None, _keychain_config())

    assert credentials is None
    assert warnings[0][0] == "Missing Keychain passwords"
    assert "security add-generic-password -a phys-user -s bastion -w" in warnings[0][1]


def test_prompt_for_cluster_credentials_reads_keyring_off_the_gui_thread(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    def _fake_run_blocking_call(parent, op, **kwargs):
        calls.append({"parent": parent, **kwargs})
        return op()

    monkeypatch.setattr(keychain_module.sys, "platform", "linux")
    monkeypatch.setattr(ui_module, "run_blocking_call", _fake_run_blocking_call)
    monkeypatch.setattr(
        ui_module,
        "load_keychain_credentials",
        lambda _config: SSHCredentials(target_secret="glam-secret", jump_secret="physics-secret"),
    )

    credentials = ui_module.prompt_for_cluster_credentials(None, _keychain_config())

    assert credentials == SSHCredentials(target_secret="glam-secret", jump_secret="physics-secret")
    assert calls[0]["cancellable"] is True
    assert calls[0]["title"] == "System keyring passwords"


def test_prompt_for_cluster_credentials_returns_none_when_keyring_lookup_cancelled(
    monkeypatch,
) -> None:
    prompts: list[str] = []
    warnings: list[str] = []

    def _cancelled(*_args, **_kwargs):
        raise ui_module.BlockingCallCancelled("Reading passwords")

    monkeypatch.setattr(ui_module, "is_glamdring_keychain_supported", lambda _config: True)
    monkeypatch.setattr(ui_module, "run_blocking_call", _cancelled)
    monkeypatch.setattr(
        ui_module.QInputDialog,
        "getText",
        lambda *_args, **_kwargs: prompts.append("prompt") or ("", False),
    )
    monkeypatch.setattr(
        ui_module, "show_detailed_warning", lambda *_args, **_kwargs: warnings.append("warning")
    )

    assert ui_module.prompt_for_cluster_credentials(None, _keychain_config()) is None
    assert prompts == []
    assert warnings == []


def test_prompt_for_cluster_credentials_reports_missing_linux_keyring_entry(monkeypatch) -> None:
    warnings: list[tuple[str, str, str]] = []
    command = (
        "secret-tool store --label='MuFinder bastion (phys-user)' service bastion account phys-user"
    )
    monkeypatch.setattr(keychain_module.sys, "platform", "linux")

    def _raise_missing(_config):
        raise KeychainCredentialError(
            [
                KeychainCredentialIssue(
                    endpoint="jump", service="bastion", account="phys-user", command=command
                )
            ]
        )

    monkeypatch.setattr(ui_module, "load_keychain_credentials", _raise_missing)
    monkeypatch.setattr(
        ui_module,
        "show_detailed_warning",
        lambda _parent, title, summary, checks, details: warnings.append(
            (title, summary, checks, details)
        ),
    )

    credentials = ui_module.prompt_for_cluster_credentials(None, _keychain_config())

    assert credentials is None
    title, summary, checks, details = warnings[0]
    assert title == "Missing keyring passwords"
    assert summary == "MuFinder could not read the required system keyring password entries."
    assert checks == ("Store them with the setup commands under Details, then connect again.",)
    assert command in details
    assert "sudo apt install libsecret-tools" in details


def test_prompt_to_trust_host_key_names_its_actions_and_defaults_to_cancel(
    monkeypatch, answered_choices
) -> None:
    exc = SSHUnknownHostKeyError(
        hostname="glamdring.physics.ox.ac.uk",
        port=22,
        algorithm="ssh-ed25519",
        fingerprint_sha256="SHA256:test",
        key_base64="AAA",
    )

    # The stub answers with the default, which must be the safe choice.
    assert ui_module.prompt_to_trust_host_key(None, _config(), exc) is False
    (prompt,) = answered_choices
    assert prompt["choices"] == [("trust", "Trust host key"), ("cancel", "Cancel")]
    assert (prompt["default"], prompt["escape"]) == ("cancel", "cancel")
    assert "Fingerprint: SHA256:test" in prompt["detailed_text"]

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "trust")
    assert ui_module.prompt_to_trust_host_key(None, _config(), exc) is True
