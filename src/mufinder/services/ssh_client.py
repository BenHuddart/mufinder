"""Paramiko-backed SSH and SFTP convenience wrapper."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from enum import StrEnum
import hashlib
import logging
import importlib
from pathlib import Path
import posixpath
import shlex
import stat as stat_module
from typing import Any

from mufinder.domain.cluster import ClusterConfig


_LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TrustedHostKeyRecord:
    """Persisted trusted host-key material for one endpoint."""

    algorithm: str
    key_base64: str


@dataclass(frozen=True, slots=True)
class SSHCredentials:
    """Secrets needed for a target SSH connection and optional jump host."""

    target_secret: str | None = field(default=None, repr=False)
    jump_secret: str | None = field(default=None, repr=False)

    @classmethod
    def from_legacy_password(cls, password: str | None) -> "SSHCredentials":
        return cls(target_secret=password, jump_secret=password)


class SignInFailure(StrEnum):
    """What is known about why signing in to an SSH server failed."""

    #: The server did not accept the key or password offered.
    REFUSED = "refused"
    #: The configured key file is missing, unreadable or not a private key.
    KEY_UNREADABLE = "key_unreadable"
    #: The configured key file is encrypted and no passphrase was given.
    PASSPHRASE_NEEDED = "passphrase_needed"
    #: The key file is encrypted and did not open with the passphrase given:
    #: the passphrase is wrong or the file is damaged, which look the same.
    PASSPHRASE_NOT_ACCEPTED = "passphrase_not_accepted"


class SSHAuthenticationError(ConnectionError):
    """Raised when signing in to an SSH endpoint fails.

    ``endpoint`` is ``"target"`` or ``"jump"``, ``reason`` a :class:`SignInFailure`.
    ``secret_may_help`` is false when entering a password or passphrase and
    connecting again cannot change the outcome, such as a missing key file.
    """

    def __init__(
        self,
        message: str,
        *,
        endpoint: str = "target",
        reason: SignInFailure = SignInFailure.REFUSED,
        secret_may_help: bool = True,
    ) -> None:
        self.endpoint = endpoint
        self.reason = reason
        self.secret_may_help = secret_may_help
        super().__init__(message)


class SSHTransportError(ConnectionError):
    """Raised when the SSH transport or session to ``endpoint`` cannot be established."""

    def __init__(self, message: str, *, endpoint: str = "target") -> None:
        self.endpoint = endpoint
        super().__init__(message)


class SSHProtocolBannerError(SSHTransportError):
    """Raised when the remote endpoint does not present an SSH banner."""

    def __init__(self, *, hostname: str, port: int, details: str, endpoint: str = "target") -> None:
        self.hostname = hostname
        self.port = int(port)
        self.details = details.strip()
        message = (
            f"The server at {hostname}:{port} accepted the connection but did not send "
            "a valid SSH protocol banner."
        )
        if self.details:
            message = f"{message}\n\nTechnical detail: {self.details}"
        super().__init__(message, endpoint=endpoint)


class SSHUnknownHostKeyError(ConnectionError):
    """Raised when the remote host key is not yet trusted."""

    def __init__(
        self,
        *,
        hostname: str,
        port: int,
        algorithm: str,
        fingerprint_sha256: str,
        key_base64: str,
        endpoint: str = "target",
    ) -> None:
        self.hostname = hostname
        self.port = int(port)
        self.algorithm = algorithm
        self.fingerprint_sha256 = fingerprint_sha256
        self.key_base64 = key_base64
        self.endpoint = endpoint
        super().__init__(f"SSH host key for {hostname}:{port} is not trusted.")


class SSHHostKeyMismatchError(ConnectionError):
    """Raised when a stored host key does not match the presented one."""

    def __init__(
        self,
        *,
        hostname: str,
        port: int,
        expected_algorithm: str,
        expected_fingerprint_sha256: str,
        presented_algorithm: str,
        presented_fingerprint_sha256: str,
        endpoint: str = "target",
    ) -> None:
        self.hostname = hostname
        self.port = int(port)
        self.expected_algorithm = expected_algorithm
        self.expected_fingerprint_sha256 = expected_fingerprint_sha256
        self.presented_algorithm = presented_algorithm
        self.presented_fingerprint_sha256 = presented_fingerprint_sha256
        self.endpoint = endpoint
        super().__init__(f"SSH host key mismatch for {hostname}:{port}.")


def trusted_host_settings_prefix(config: ClusterConfig, *, endpoint: str = "target") -> str:
    """Return the QSettings prefix used for one trusted host entry."""

    lookup = trusted_host_lookup_name(config, endpoint=endpoint)
    if endpoint == "jump":
        return f"trusted_host_keys/{config.name}/jump/{lookup}"
    return f"trusted_host_keys/{config.name}/{lookup}"


def trusted_host_lookup_name(config: ClusterConfig, *, endpoint: str = "target") -> str:
    """Return the host-key lookup name used by OpenSSH/Paramiko."""

    if endpoint == "jump":
        hostname = config.jump_hostname.strip()
        port = int(config.jump_port)
    else:
        hostname = config.hostname.strip()
        port = int(config.port)
    return hostname if port == 22 else f"[{hostname}]:{port}"


def load_trusted_host_key(
    settings,
    config: ClusterConfig,
    *,
    endpoint: str = "target",
) -> TrustedHostKeyRecord | None:
    """Load one trusted host key from user-scoped settings."""

    if settings is None:
        return None
    prefix = trusted_host_settings_prefix(config, endpoint=endpoint)
    algorithm = str(settings.value(f"{prefix}/algorithm", "", str) or "").strip()
    key_base64 = str(settings.value(f"{prefix}/key_base64", "", str) or "").strip()
    if not algorithm or not key_base64:
        return None
    return TrustedHostKeyRecord(algorithm=algorithm, key_base64=key_base64)


def save_trusted_host_key(
    settings,
    config: ClusterConfig,
    *,
    algorithm: str,
    key_base64: str,
    endpoint: str = "target",
) -> None:
    """Persist one trusted host key in user-scoped settings."""

    if settings is None:
        return
    prefix = trusted_host_settings_prefix(config, endpoint=endpoint)
    settings.setValue(f"{prefix}/algorithm", algorithm.strip())
    settings.setValue(f"{prefix}/key_base64", key_base64.strip())


def _is_protocol_banner_error(exc: BaseException) -> bool:
    detail = _format_exception_detail(exc).casefold()
    return "error reading ssh protocol banner" in detail or "ssh protocol banner" in detail


def _signing_in(client) -> bool:
    """Return whether ``client`` finished the key exchange and is open but not signed in."""

    transport = client.get_transport()
    if transport is None or not transport.is_active() or transport.is_authenticated():
        return False
    try:
        # Raises until the key exchange is done, as when the server sends no banner.
        transport.get_remote_server_key()
    except Exception:  # noqa: BLE001
        return False
    return True


def _key_file_failure(paramiko, key_path: str, passphrase: str | None) -> SignInFailure:
    """Return what can be told of a failed key sign-in from the key file alone.

    The file is opened as each key type Paramiko tries. The passphrase is only
    used to open the file, never kept or shown.
    """

    if not key_path:
        return SignInFailure.REFUSED
    # Paramiko reads the private key beside a configured certificate.
    path = str(Path(key_path).expanduser()).removesuffix("-cert.pub")
    key_types = [
        getattr(paramiko, name)
        for name in ("RSAKey", "DSSKey", "ECDSAKey", "Ed25519Key")
        if hasattr(paramiko, name)
    ]
    encrypted = False
    for password in ([passphrase] if passphrase else []) + [None]:
        for key_type in key_types:
            try:
                key_type.from_private_key_file(path, password)
            except paramiko.PasswordRequiredException:
                encrypted = True
            except Exception:  # noqa: BLE001 - any other failure means not this type or passphrase.
                continue
            else:
                return SignInFailure.REFUSED
    if not encrypted:
        return SignInFailure.KEY_UNREADABLE
    return SignInFailure.PASSPHRASE_NOT_ACCEPTED if passphrase else SignInFailure.PASSPHRASE_NEEDED


def _format_exception_detail(exc: BaseException) -> str:
    text = str(exc).strip()
    if text:
        return text
    return exc.__class__.__name__


class SSHConnection:
    """Manage one SSH transport and SFTP session for a cluster."""

    def __init__(self, config: ClusterConfig, *, settings=None) -> None:
        self._config = config
        self._settings = settings
        self._client = None
        self._jump_client = None
        self._jump_channel = None
        self._sftp = None
        # Clients a connect is opening, so abort can reach them; see abort.
        self._connecting_clients: list[Any] = []
        self._aborted = False

    @property
    def is_connected(self) -> bool:
        if self._client is None:
            return False
        transport = self._client.get_transport()
        return bool(transport and transport.is_active())

    def connect(
        self,
        password: str | None = None,
        *,
        credentials: SSHCredentials | None = None,
    ) -> None:
        """Open SSH and SFTP connections."""

        paramiko = self._import_paramiko()
        resolved_credentials = credentials or SSHCredentials.from_legacy_password(password)

        if self.is_connected:
            return

        hostname = self._config.hostname.strip()
        if not hostname:
            raise ConnectionError("Cluster hostname is required.")

        jump_client = None
        jump_channel = None
        client = None
        try:
            if self._config.jump_host_enabled:
                if not self._config.jump_hostname.strip():
                    raise ConnectionError(
                        "Jump host name is required when jump-host access is enabled."
                    )
                if not self._config.jump_username.strip():
                    raise ConnectionError(
                        "Jump host username is required when jump-host access is enabled."
                    )
                jump_client = self._connect_endpoint(
                    paramiko,
                    endpoint="jump",
                    secret=resolved_credentials.jump_secret,
                )
                jump_transport = jump_client.get_transport()
                if jump_transport is None or not jump_transport.is_active():
                    raise SSHTransportError("Jump host transport is not active.", endpoint="jump")
                try:
                    jump_channel = jump_transport.open_channel(
                        "direct-tcpip",
                        (hostname, int(self._config.port)),
                        ("127.0.0.1", 0),
                    )
                except Exception as exc:  # noqa: BLE001
                    self._raise_if_aborted()
                    # The jump host is signed in to; it is the cluster it cannot reach.
                    raise SSHTransportError(
                        "The jump host could not open a connection to "
                        f"{hostname}:{self._config.port}: {_format_exception_detail(exc)}"
                    ) from exc

            self._raise_if_aborted()
            client = self._connect_endpoint(
                paramiko,
                endpoint="target",
                secret=resolved_credentials.target_secret,
                sock=jump_channel,
            )
            try:
                sftp = client.open_sftp()
            except Exception as exc:  # noqa: BLE001
                client.close()
                raise ConnectionError(f"Failed to open SFTP session: {exc}") from exc
            self._raise_if_aborted()
        except Exception:
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
            if jump_channel is not None:
                try:
                    jump_channel.close()
                except Exception:  # noqa: BLE001
                    pass
            if jump_client is not None:
                try:
                    jump_client.close()
                except Exception:  # noqa: BLE001
                    pass
            self._connecting_clients = []
            raise

        # Set before the clients leave _connecting_clients; abort reads that first.
        self._client = client
        self._jump_client = jump_client
        self._jump_channel = jump_channel
        self._sftp = sftp
        self._connecting_clients = []
        _LOG.debug("Connected to cluster %s", self._config.name)

    def _connect_endpoint(
        self,
        paramiko,
        *,
        endpoint: str,
        secret: str | None,
        sock=None,
    ):
        self._raise_if_aborted()
        ssh_exception_type = getattr(paramiko, "SSHException", RuntimeError)
        client = paramiko.SSHClient()
        client.load_system_host_keys()
        self._load_app_trusted_host_key(paramiko, client, endpoint=endpoint)

        self._connecting_clients.append(client)
        hostname, port, username, auth_method, key_path = self._endpoint_connection_fields(endpoint)
        client.set_missing_host_key_policy(_MissingHostKeyPolicy(port=port, endpoint=endpoint))
        base_kwargs: dict[str, Any] = {
            "hostname": hostname,
            "port": port,
            "username": username,
            "timeout": 20,
            "banner_timeout": 30,
            "auth_timeout": 30,
        }
        if sock is not None:
            base_kwargs["sock"] = sock

        try:
            if auth_method == "password":
                if not secret:
                    label = "jump host" if endpoint == "jump" else "password"
                    raise SSHAuthenticationError(
                        f"Password is required for {label} authentication.", endpoint=endpoint
                    )
                client.connect(
                    **base_kwargs,
                    password=secret,
                    look_for_keys=False,
                    allow_agent=False,
                )
            else:
                key_kwargs: dict[str, Any] = {
                    "look_for_keys": True,
                    "allow_agent": True,
                }
                if key_path:
                    key_kwargs["key_filename"] = str(Path(key_path).expanduser())
                if secret:
                    key_kwargs["passphrase"] = secret
                try:
                    client.connect(**base_kwargs, **key_kwargs)
                except paramiko.AuthenticationException:
                    self._raise_if_aborted()
                    if not secret:
                        raise
                    # Only an error Paramiko itself calls an authentication failure
                    # sends the secret on as a password.
                    client.connect(
                        **base_kwargs,
                        password=secret,
                        look_for_keys=False,
                        allow_agent=False,
                    )
        except SSHUnknownHostKeyError:
            raise
        except paramiko.BadHostKeyException as exc:
            raise SSHHostKeyMismatchError(
                hostname=hostname,
                port=port,
                expected_algorithm=exc.expected_key.get_name(),
                expected_fingerprint_sha256=_host_key_fingerprint_sha256(exc.expected_key),
                presented_algorithm=exc.key.get_name(),
                presented_fingerprint_sha256=_host_key_fingerprint_sha256(exc.key),
                endpoint=endpoint,
            ) from exc
        except ConnectionError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._raise_if_aborted()
            authentication_error = isinstance(exc, paramiko.AuthenticationException)
            if authentication_error or _signing_in(client):
                # Paramiko raises the last error it met while trying keys, often a
                # failure to read the key file as another key type; the session it had
                # negotiated, still open, shows that it was signing in that failed.
                reason = (
                    _key_file_failure(paramiko, key_path, secret)
                    if auth_method != "password"
                    else SignInFailure.REFUSED
                )
                raise SSHAuthenticationError(
                    f"SSH authentication failed: {_format_exception_detail(exc)}",
                    endpoint=endpoint,
                    reason=reason,
                    secret_may_help=authentication_error
                    or reason is SignInFailure.PASSPHRASE_NEEDED,
                ) from exc
            if _is_protocol_banner_error(exc):
                raise SSHProtocolBannerError(
                    hostname=hostname,
                    port=port,
                    details=str(exc),
                    endpoint=endpoint,
                ) from exc
            if isinstance(exc, ssh_exception_type):
                raise SSHTransportError(
                    f"SSH transport negotiation failed: {exc}", endpoint=endpoint
                ) from exc
            raise SSHTransportError(
                f"SSH connection failed: {_format_exception_detail(exc)}", endpoint=endpoint
            ) from exc

        transport = client.get_transport()
        if transport is not None:
            transport.set_keepalive(60)
        return client

    def _endpoint_connection_fields(self, endpoint: str) -> tuple[str, int, str, str, str]:
        if endpoint == "jump":
            return (
                self._config.jump_hostname.strip(),
                int(self._config.jump_port),
                self._config.jump_username.strip(),
                self._config.jump_auth_method.strip().lower(),
                self._config.jump_key_path.strip(),
            )
        return (
            self._config.hostname.strip(),
            int(self._config.port),
            self._config.username.strip(),
            self._config.auth_method.strip().lower(),
            self._config.key_path.strip(),
        )

    def abort(self) -> None:
        """Close the SSH transports, ending any call blocked on them, from any thread.

        For closing the application while another thread is stuck in an SSH
        call. paramiko's ``Transport.close`` may be called from any thread: it
        closes the socket and every channel, which wakes a read, a wait for a
        command's exit status or a channel open blocked on them, so the call
        raises. A connect in progress is closed too, and stops at its next
        step. The objects themselves are left for :meth:`disconnect`, on the
        thread that uses them.
        """

        self._aborted = True
        clients = [*self._connecting_clients, self._client, self._jump_client]
        for client in clients:
            transport = client.get_transport() if client is not None else None
            if transport is None:
                continue
            try:
                transport.close()
            except Exception:  # noqa: BLE001 - best effort while closing
                pass

    def _raise_if_aborted(self) -> None:
        if self._aborted:
            raise SSHTransportError("The SSH connection was closed while connecting.")

    def disconnect(self) -> None:
        """Close SSH and SFTP resources."""

        if self._sftp is not None:
            try:
                self._sftp.close()
            except Exception:  # noqa: BLE001
                pass
        if self._client is not None:
            try:
                self._client.close()
            except Exception:  # noqa: BLE001
                pass
        if self._jump_channel is not None:
            try:
                self._jump_channel.close()
            except Exception:  # noqa: BLE001
                pass
        if self._jump_client is not None:
            try:
                self._jump_client.close()
            except Exception:  # noqa: BLE001
                pass
        self._client = None
        self._jump_client = None
        self._jump_channel = None
        self._sftp = None
        _LOG.debug("Disconnected from cluster %s", self._config.name)

    def stat(self, remote_path: str):
        """Return stat info for remote path, or None if it does not exist."""

        sftp = self._require_sftp()
        try:
            return sftp.stat(remote_path)
        except IOError:
            return None

    def exists(self, remote_path: str) -> bool:
        return self.stat(remote_path) is not None

    def is_dir(self, remote_path: str) -> bool:
        attributes = self.stat(remote_path)
        if attributes is None:
            return False
        return bool(attributes.st_mode & 0o040000)

    def is_file(self, remote_path: str) -> bool:
        attributes = self.stat(remote_path)
        if attributes is None:
            return False
        return bool(attributes.st_mode & 0o100000)

    def mtime(self, remote_path: str) -> float | None:
        """Return the remote path's modification time, or ``None`` if unknown.

        Epoch seconds on the *remote* filesystem's clock, so two remote paths
        can be ordered against each other without any allowance for the offset
        between this machine and the cluster. ``None`` covers both a missing
        path and an SFTP server that omits the attribute, so callers can fail
        open rather than treat "unknown" as an ordering.
        """

        attributes = self.stat(remote_path)
        value = getattr(attributes, "st_mtime", None) if attributes is not None else None
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def mkdir(self, remote_path: str, exist_ok: bool = True) -> None:
        """Create remote directory recursively."""

        sftp = self._require_sftp()
        normalized = posixpath.normpath(remote_path)
        if normalized in {"", ".", "/"}:
            return

        segments = normalized.split("/")
        current = "/" if normalized.startswith("/") else ""
        for segment in segments:
            if not segment:
                continue
            current = posixpath.join(current, segment) if current else segment
            try:
                sftp.stat(current)
            except IOError:
                try:
                    sftp.mkdir(current)
                except IOError:
                    if not exist_ok:
                        raise

    def listdir(self, remote_path: str) -> list[str]:
        sftp = self._require_sftp()
        return list(sftp.listdir(remote_path))

    def read_text(self, remote_path: str) -> str:
        return self.read_bytes(remote_path).decode("utf-8", errors="replace")

    def read_bytes(self, remote_path: str, offset: int = 0, max_bytes: int | None = None) -> bytes:
        """Return the remote file's bytes from ``offset`` to its current end.

        Lets a reader that follows a growing file fetch only what was appended
        since its last read. ``max_bytes`` caps how much one call returns, so a
        caller can fetch a large file in turns.

        The range is requested in one pipelined batch (Paramiko's ``prefetch``).
        A plain ``handle.read()`` waits for the answer to each small request
        before sending the next, which makes a file of several megabytes take
        tens of seconds.
        """

        sftp = self._require_sftp()
        with sftp.open(remote_path, "rb") as handle:
            end = int(handle.stat().st_size)
            if max_bytes is not None:
                end = min(end, offset + max_bytes)
            if end <= offset:
                return b""
            handle.seek(offset)
            handle.prefetch(end)
            return handle.read(end - offset)

    def put(self, local_path: Path, remote_path: str) -> None:
        sftp = self._require_sftp()
        source = Path(local_path)
        if not source.exists():
            raise ConnectionError(f"Local path does not exist: {source}")
        self.mkdir(posixpath.dirname(remote_path) or ".", exist_ok=True)
        sftp.put(str(source), remote_path)

    def get(self, remote_path: str, local_path: Path) -> None:
        sftp = self._require_sftp()
        destination = Path(local_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        sftp.get(remote_path, str(destination))

    def chmod(self, remote_path: str, mode: int) -> None:
        sftp = self._require_sftp()
        sftp.chmod(remote_path, mode)

    def remove(self, remote_path: str) -> None:
        sftp = self._require_sftp()
        sftp.remove(remote_path)

    def rmtree(self, remote_path: str) -> None:
        sftp = self._require_sftp()
        normalized = posixpath.normpath(remote_path)
        if normalized in {"", ".", "/"}:
            return
        if self.stat(normalized) is None:
            return
        self._rmtree_via_sftp(sftp, normalized)

    def exec_command(self, command: str, timeout: int = 30) -> tuple[int, str, str]:
        """Execute a remote shell command."""

        client = self._require_client()
        _LOG.debug("SSH exec on %s: %s", self._config.name, command)
        stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
        if stdin is not None:
            stdin.close()
        exit_code = int(stdout.channel.recv_exit_status())
        out_text = stdout.read().decode("utf-8", errors="replace")
        err_text = stderr.read().decode("utf-8", errors="replace")
        return exit_code, out_text, err_text

    def resolve_command_path(self, command_name: str, configured_path: str = "") -> str:
        """Resolve a remote command path in the active non-interactive shell."""

        configured = configured_path.strip()
        if configured:
            return configured

        name = command_name.strip()
        if not name:
            return ""

        probe = f"command -v {shlex.quote(name)}"
        exit_code, stdout, _stderr = self.exec_command(probe, timeout=10)
        if exit_code == 0 and stdout.strip():
            resolved = stdout.strip().splitlines()[0].strip()
            if resolved:
                return resolved
        return name

    def _require_client(self):
        if not self.is_connected or self._client is None:
            raise ConnectionError("SSH connection is not active.")
        return self._client

    def _require_sftp(self):
        if not self.is_connected or self._sftp is None:
            raise ConnectionError("SFTP session is not active.")
        return self._sftp

    def _load_app_trusted_host_key(self, paramiko, client, *, endpoint: str = "target") -> None:
        trusted = load_trusted_host_key(self._settings, self._config, endpoint=endpoint)
        if trusted is None:
            return

        host_keys = client.get_host_keys()
        lookup = trusted_host_lookup_name(self._config, endpoint=endpoint)
        if host_keys.lookup(lookup) is not None:
            return
        try:
            host_key = _decode_host_key(paramiko, trusted)
        except Exception as exc:  # noqa: BLE001 - a corrupt stored key must not abort the connection.
            # An undecodable/legacy trusted host key (e.g. a placeholder written by an older
            # build) would otherwise raise a cryptic paramiko error and block submission. Skip
            # it: the connection falls through to ~/.ssh/known_hosts or the missing-host-key
            # prompt, which re-saves a correct key.
            _LOG.warning(
                "Ignoring undecodable trusted host key for %s (%s/%s): %s",
                lookup,
                self._config.name,
                endpoint,
                exc,
            )
            return
        host_keys.add(lookup, trusted.algorithm, host_key)

    def _rmtree_via_sftp(self, sftp, remote_path: str) -> None:
        # ``lstat``, not ``stat``: a symlink is removed as a link and never
        # followed, so a link inside a job directory cannot lead the delete
        # into the (possibly shared) directory it points at.
        try:
            mode = sftp.lstat(remote_path).st_mode
        except FileNotFoundError:
            # Already gone (removed by something else mid-delete): nothing to do.
            return
        if stat_module.S_ISDIR(mode):
            for entry in self.listdir(remote_path):
                child = posixpath.join(remote_path, entry)
                self._rmtree_via_sftp(sftp, child)
            sftp.rmdir(remote_path)
            return
        sftp.remove(remote_path)

    @staticmethod
    def _import_paramiko():
        try:
            paramiko = importlib.import_module("paramiko")
        except Exception as exc:  # noqa: BLE001
            raise ConnectionError("paramiko is required for SSH support.") from exc
        return paramiko


class _MissingHostKeyPolicy:
    """Raise a structured error for unknown host keys."""

    def __init__(self, *, port: int, endpoint: str = "target") -> None:
        self._port = int(port)
        self._endpoint = endpoint

    def missing_host_key(self, _client, hostname: str, key) -> None:
        raise SSHUnknownHostKeyError(
            hostname=hostname,
            port=self._port,
            algorithm=key.get_name(),
            fingerprint_sha256=_host_key_fingerprint_sha256(key),
            key_base64=key.get_base64(),
            endpoint=self._endpoint,
        )


def _host_key_fingerprint_sha256(key) -> str:
    raw = key.asbytes() if hasattr(key, "asbytes") else base64.b64decode(key.get_base64())
    encoded = base64.b64encode(hashlib.sha256(raw).digest()).decode("ascii").rstrip("=")
    return f"SHA256:{encoded}"


def _decode_host_key(paramiko, trusted: TrustedHostKeyRecord):
    raw = base64.b64decode(trusted.key_base64.encode("ascii"))
    key_type = trusted.algorithm.strip()
    if key_type == "ssh-rsa":
        return paramiko.RSAKey(data=raw)
    if key_type == "ssh-ed25519":
        return paramiko.Ed25519Key(data=raw)
    if key_type == "ssh-dss":
        return paramiko.DSSKey(data=raw)
    if key_type.startswith("ecdsa-sha2-"):
        return paramiko.ECDSAKey(data=raw)
    raise SSHTransportError(f"Unsupported trusted host key algorithm: {key_type}")
