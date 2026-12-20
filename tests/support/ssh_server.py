"""A real SSH server on 127.0.0.1 and generated client keys, for sign-in tests.

The server accepts the public keys and the password it is given and nothing
else, records each password tried, and forwards ``direct-tcpip`` channels so
that it can stand in for a jump host. Keys are written in the formats users
have: PEM and OpenSSH, with and without a passphrase.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
import select
import socket
import threading

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
import paramiko

#: The passphrase of every encrypted key :func:`write_key` writes.
KEY_PASSPHRASE = "key-passphrase"


def write_key(folder: Path, kind: str, key_format: str, *, encrypted: bool = False) -> Path:
    """Write a new ``kind`` (``rsa``, ``ecdsa``, ``ed25519``) private key and its ``.pub``."""

    private = {
        "rsa": lambda: rsa.generate_private_key(public_exponent=65537, key_size=2048),
        "ecdsa": lambda: ec.generate_private_key(ec.SECP256R1()),
        "ed25519": ed25519.Ed25519PrivateKey.generate,
    }[kind]()
    encryption = (
        serialization.BestAvailableEncryption(KEY_PASSPHRASE.encode())
        if encrypted
        else serialization.NoEncryption()
    )
    private_format = {
        "pem": serialization.PrivateFormat.TraditionalOpenSSL,
        "openssh": serialization.PrivateFormat.OpenSSH,
    }[key_format]
    path = folder / f"{kind}_{key_format}{'_encrypted' if encrypted else ''}"
    path.write_bytes(private.private_bytes(serialization.Encoding.PEM, private_format, encryption))
    path.with_name(path.name + ".pub").write_bytes(
        private.public_key().public_bytes(
            serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
        )
    )
    return path


def public_key_blob(path: Path) -> str:
    """Return the base64 key blob of the ``.pub`` file beside private key ``path``."""

    return path.with_name(path.name + ".pub").read_text().split()[1]


class _Server(paramiko.ServerInterface):
    def __init__(self, server: LocalSSHServer) -> None:
        self._server = server
        self.forwards: dict[int, socket.socket] = {}

    def get_allowed_auths(self, username: str) -> str:
        return "publickey,password"

    def check_auth_publickey(self, username: str, key: paramiko.PKey) -> int:
        accepted = key.get_base64() in self._server.accepted_keys
        return paramiko.AUTH_SUCCESSFUL if accepted else paramiko.AUTH_FAILED

    def check_auth_password(self, username: str, password: str) -> int:
        self._server.passwords_tried.append(password)
        accepted = self._server.password is not None and password == self._server.password
        return paramiko.AUTH_SUCCESSFUL if accepted else paramiko.AUTH_FAILED

    def check_channel_request(self, kind: str, chanid: int) -> int:
        return paramiko.OPEN_SUCCEEDED

    def check_channel_direct_tcpip_request(self, chanid: int, origin, destination) -> int:  # noqa: ANN001
        try:
            self.forwards[chanid] = socket.create_connection(destination, timeout=5)
        except OSError:
            return paramiko.OPEN_FAILED_CONNECT_FAILED
        return paramiko.OPEN_SUCCEEDED


@cache
def session_host_key() -> paramiko.RSAKey:
    """Return one cached RSA host key reused across local SSH test servers in this process."""

    return paramiko.RSAKey.generate(2048)


def _relay(channel: paramiko.Channel, sock: socket.socket, stopping: threading.Event) -> None:
    with sock:
        while True:
            readable, _, _ = select.select([channel, sock], [], [], 0.02)
            if channel.closed:
                return
            source, sink = (channel, sock) if channel in readable else (sock, channel)
            if source not in readable:
                continue
            data = source.recv(65536)
            try:
                if not data:
                    channel.close()
                    return
                sink.sendall(data)
            except EOFError:
                # The jump host may close the transport between select and send.
                if not stopping.is_set() and not channel.closed:
                    raise
                return


class LocalSSHServer:
    """An SSH server on 127.0.0.1 that accepts ``accepted_keys`` and ``password``.

    With ``speaks_ssh`` false it answers each connection as a web server would;
    with ``listening`` false it holds its port without listening, so a
    connection to it is refused.
    """

    def __init__(
        self,
        *,
        accepted_keys: tuple[Path, ...] = (),
        password: str | None = None,
        speaks_ssh: bool = True,
        listening: bool = True,
    ) -> None:
        self.accepted_keys = {public_key_blob(path) for path in accepted_keys}
        self.password = password
        self.speaks_ssh = speaks_ssh
        self.passwords_tried: list[str] = []
        self.host_key = session_host_key()
        self._stopping = threading.Event()
        self._listener_thread: threading.Thread | None = None
        self._transports: list[paramiko.Transport] = []
        self._threads: list[threading.Thread] = []
        if listening:
            self._listener = socket.create_server(("127.0.0.1", 0))
            self._listener_thread = threading.Thread(target=self._serve, daemon=True)
            self._listener_thread.start()
        else:
            self._listener = socket.socket()
            self._listener.bind(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]

    def _start(self, target, *args) -> None:  # noqa: ANN001
        thread = threading.Thread(target=target, args=args, daemon=True)
        self._threads.append(thread)
        thread.start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _address = self._listener.accept()
            except OSError:
                return
            if not self.speaks_ssh:
                with conn:
                    # Read the client's identification before closing. Unread bytes
                    # can reset the socket on Windows and strand the jump relay.
                    conn.settimeout(5)
                    with conn.makefile("rb") as stream:
                        stream.readline(256)
                    conn.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                continue
            transport = paramiko.Transport(conn)
            transport.add_server_key(self.host_key)
            transport.set_subsystem_handler(
                "sftp", paramiko.SFTPServer, paramiko.SFTPServerInterface
            )
            server = _Server(self)
            try:
                transport.start_server(server=server)
            except (paramiko.SSHException, EOFError, OSError):
                continue
            self._transports.append(transport)
            self._start(self._accept, transport, server)

    def _accept(self, transport: paramiko.Transport, server: _Server) -> None:
        while not self._stopping.is_set() and transport.is_active():
            channel = transport.accept(0.05)
            sock = server.forwards.pop(channel.get_id(), None) if channel is not None else None
            if sock is not None:
                self._start(_relay, channel, sock, self._stopping)

    def close(self) -> None:
        """Stop serving and wait for the server's threads to end."""

        self._stopping.set()
        try:
            # Wakes the blocked accept, which closing alone does not.
            self._listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._listener.close()
        # A handshake already in progress can still register its transport.
        if self._listener_thread is not None:
            self._listener_thread.join(5)
        for transport in self._transports:
            transport.close()
        for thread in self._threads:
            thread.join(5)
        assert self._listener_thread is None or not self._listener_thread.is_alive()
        assert not any(thread.is_alive() for thread in self._threads)
