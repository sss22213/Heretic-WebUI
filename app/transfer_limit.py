# SPDX-License-Identifier: AGPL-3.0-or-later
"""Caps the speed of the WebUI's internet transfers.

The container has no `tc` and no NET_ADMIN, so the cap lives in user space: a
CONNECT proxy on 127.0.0.1, run in a thread with its own event loop. While the
limit is on, HTTPS_PROXY/https_proxy point at it, so huggingface_hub, hf_xet,
git and every subprocess started afterwards tunnel their HTTPS connections
through it. HTTP_PROXY is left alone: plain-http traffic (the Ollama server)
never reaches the proxy.

Each direction has one token bucket shared by all tunnels, so the caps are
totals. A tunnel reads from a socket only when its direction has tokens, so a
fast sender is slowed by TCP flow control instead of piling up in memory.
Destinations on loopback, private or link-local addresses are relayed without
a limit and are not counted.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import socket
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable, MutableMapping
from pathlib import Path

from pydantic import BaseModel, field_validator

MB = 1_000_000  # the UI's unit: 1 MB = 1,000,000 bytes
LIMIT_MIN_MB_S = 0.01
LIMIT_MAX_MB_S = 10_000
# A fixed port, so a command run in a shell inside the container (which does
# not inherit the WebUI's environment) can be pointed at the limiter by hand.
# TRANSFER_LIMIT_PORT overrides it; 0 takes any free port.
DEFAULT_PORT = 18080

# Variables the WebUI sets while the limit is on. HTTP_PROXY is deliberately
# not among them, so plain-http calls never touch the proxy.
ROUTE_VARIABLES = ("HTTPS_PROXY", "https_proxy")
# Any of these set before the WebUI starts means the deployment already routes
# traffic through a proxy of its own; replacing it would break that routing.
FOREIGN_PROXY_VARIABLES = (
    "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy",
)


class NetworkLimitSettings(BaseModel):
    enabled: bool = False
    download_limit_mb_s: float | None = None
    upload_limit_mb_s: float | None = None

    @field_validator("download_limit_mb_s", "upload_limit_mb_s")
    @classmethod
    def within_bounds(cls, value: float | None, info) -> float | None:
        if value is None:
            return None
        # NaN fails both comparisons, infinity the upper one.
        if not LIMIT_MIN_MB_S <= value <= LIMIT_MAX_MB_S:
            label = "下載" if info.field_name == "download_limit_mb_s" else "上傳"
            raise ValueError(
                f"{label}速度上限必須介於 {LIMIT_MIN_MB_S:g} 與 {LIMIT_MAX_MB_S:g} MB/s 之間"
            )
        return value


def configured_port(environ: MutableMapping[str, str]) -> int:
    """TRANSFER_LIMIT_PORT when it is a port number, else DEFAULT_PORT."""
    raw = str(environ.get("TRANSFER_LIMIT_PORT", "") or "").strip()
    if raw.isdigit() and int(raw) <= 65535:
        return int(raw)
    return DEFAULT_PORT


def foreign_proxy_variable(environ: MutableMapping[str, str]) -> str | None:
    """The first proxy variable the environment already sets, if any."""
    for name in FOREIGN_PROXY_VARIABLES:
        if str(environ.get(name, "") or "").strip():
            return name
    return None


def is_local_address(address: str) -> bool:
    """Whether a connected peer is on this host or the local network."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_unspecified


class TokenBucket:
    """The bytes one direction may move now, shared by all of its tunnels.

    A reader waits until a full read's worth of tokens is there, reads at most
    that much and pays for what it got. Concurrent readers can overdraw the
    balance by a read or so; the next ones wait the debt off, so the average
    holds. A rate of None means no limit.
    """

    # One read moves about this many seconds of traffic at the current rate:
    # short enough that a low cap trickles instead of bursting, long enough
    # that a high cap does not cost a wake-up per few kilobytes.
    SLICE = 0.05
    MIN_READ = 1024
    MAX_READ = 256 * 1024
    UNLIMITED_READ = 256 * 1024

    def __init__(self, rate: float | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self._rate: float | None = None
        self._tokens = 0.0
        self._updated = clock()
        # Counts cap changes, so a read sized for an earlier cap is known.
        self._generation = 0
        self.set_rate(rate)

    @property
    def rate(self) -> float | None:
        return self._rate

    def _read_size(self) -> int:
        if self._rate is None:
            return self.UNLIMITED_READ
        return int(min(self.MAX_READ, max(self.MIN_READ, self._rate * self.SLICE)))

    def _refill(self) -> None:
        now = self._clock()
        if self._rate is not None:
            # An idle direction saves up at most two reads, so a pause never
            # turns into a burst of seconds.
            self._tokens = min(2 * self._read_size(), self._tokens + (now - self._updated) * self._rate)
        self._updated = now

    def set_rate(self, rate: float | None) -> None:
        with self._lock:
            self._refill()
            self._rate = float(rate) if rate else None
            self._generation += 1
            if self._rate is None:
                self._tokens = 0.0
            else:
                # A debt run up at a higher rate would otherwise stall the
                # direction for long after the cap was lowered.
                read = self._read_size()
                self._tokens = max(-read, min(self._tokens, 2 * read))

    def read_size(self) -> tuple[int, int]:
        """The most one read may take now, and the cap setting it was sized for."""
        with self._lock:
            return self._read_size(), self._generation

    def delay(self) -> float:
        """Seconds until a full read is allowed; 0 when it is allowed now."""
        with self._lock:
            if self._rate is None:
                return 0.0
            self._refill()
            missing = self._read_size() - self._tokens
            return missing / self._rate if missing > 0 else 0.0

    def consume(self, count: int, generation: int | None = None) -> None:
        """Pay for bytes read; `generation` is what read_size() returned with the size."""
        with self._lock:
            if self._rate is None:
                return
            self._refill()
            self._tokens -= count
            if generation is not None and generation != self._generation:
                # The read was sized for an earlier cap, or for none: a 256 KiB
                # read charged in full at 0.01 MB/s would stall for 25 seconds.
                self._tokens = max(self._tokens, -self._read_size())


class RateMeter:
    """Bytes per second over the last `window` seconds, kept in time bins."""

    def __init__(self, window: float = 2.0, bins: int = 8, clock: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self._width = window / bins
        self._counts = [0] * bins
        self._slot = int(clock() / self._width)

    def _advance(self) -> None:
        slot = int(self._clock() / self._width)
        steps = min(slot - self._slot, len(self._counts))
        for offset in range(1, steps + 1):
            self._counts[(self._slot + offset) % len(self._counts)] = 0
        self._slot = max(slot, self._slot)

    def add(self, count: int) -> None:
        with self._lock:
            self._advance()
            self._counts[self._slot % len(self._counts)] += count

    def rate(self) -> float:
        with self._lock:
            self._advance()
            # The current bin is partly filled; count the time it covers so far.
            elapsed = (len(self._counts) - 1) * self._width + (
                self._clock() - self._slot * self._width
            )
            return sum(self._counts) / elapsed if elapsed > 0 else 0.0


def _new_event_loop() -> asyncio.AbstractEventLoop:
    try:
        import uvloop  # the image has it; the host's test run may not
    except ImportError:
        return asyncio.new_event_loop()
    return uvloop.new_event_loop()


class LimitingProxy:
    """A CONNECT proxy on 127.0.0.1 that caps the total rate of each direction."""

    HEAD_LIMIT = 16 * 1024
    HEAD_TIMEOUT = 30.0
    CONNECT_TIMEOUT = 30.0
    ADDRESS_TIMEOUT = 10.0
    # The longest a waiting reader sleeps before it looks at the bucket again,
    # so a changed cap reaches running tunnels within this time.
    MAX_SLEEP = 0.1

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        is_local: Callable[[str], bool] = is_local_address,
    ) -> None:
        self.is_local = is_local
        self.download = TokenBucket()
        self.upload = TokenBucket()
        self.download_meter = RateMeter()
        self.upload_meter = RateMeter()
        self.download_total = 0
        self.upload_total = 0
        self.connections = 0  # internet tunnels open right now
        self._host = host
        self._requested_port = port
        self.port: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._listener: socket.socket | None = None
        self._accepting: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self._ready = threading.Event()
        self._failure: BaseException | None = None

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self.port}"

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _bind(self) -> socket.socket:
        # The requested port, or any free one when something else holds it:
        # the limit must not fail over a port that only matters to commands
        # typed by hand, which can read the address from the status.
        for port in dict.fromkeys((self._requested_port, 0)):
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                # Lets a restarted WebUI bind while old connections linger in
                # TIME_WAIT; two listeners on one port are still refused.
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((self._host, port))
                listener.listen(512)
                listener.setblocking(False)
                return listener
            except OSError:
                listener.close()
                if port == 0:
                    raise
        raise AssertionError("unreachable")

    def start(self) -> None:
        if self.running:
            return
        listener = self._bind()
        self._listener = listener
        self.port = listener.getsockname()[1]
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="transfer-limit-proxy", daemon=True)
        self._thread.start()
        self._ready.wait(10)
        if self._failure is not None:
            raise RuntimeError(f"限速代理無法啟動：{self._failure}") from self._failure

    def stop(self) -> None:
        """Close the listener and every tunnel; used by tests and shutdown."""
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        loop.call_soon_threadsafe(self._shutdown)
        thread.join(10)
        self._thread = None

    def set_limits(self, download: float | None, upload: float | None) -> None:
        """Caps in bytes per second, None for no cap; open tunnels follow at once."""
        self.download.set_rate(download)
        self.upload.set_rate(upload)

    def _run(self) -> None:
        loop = _new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            self._accepting = loop.create_task(self._accept())
            loop.call_soon(self._ready.set)
            loop.run_forever()
        except BaseException as exc:  # noqa: BLE001 - reported to start()
            self._failure = exc
            self._ready.set()
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()
                self._loop = None

    def _shutdown(self) -> None:
        tasks = [task for task in (self._accepting, *self._tasks) if task is not None]
        for task in tasks:
            task.cancel()

        async def finish() -> None:
            await asyncio.gather(*tasks, return_exceptions=True)
            # Closed only once nothing waits on it any more.
            if self._listener is not None:
                self._listener.close()
                self._listener = None
            asyncio.get_running_loop().stop()

        asyncio.ensure_future(finish())

    async def _accept(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._listener is not None
        while True:
            try:
                client, _ = await loop.sock_accept(self._listener)
            except asyncio.CancelledError:
                raise
            except OSError:
                # Out of file descriptors and the like: back off a little
                # instead of spinning, and keep serving the open tunnels.
                await asyncio.sleep(0.1)
                continue
            client.setblocking(False)
            task = loop.create_task(self._serve(client))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _read_head(self, client: socket.socket) -> tuple[bytes, bytes]:
        loop = asyncio.get_running_loop()
        buffer = b""
        while b"\r\n\r\n" not in buffer:
            if len(buffer) > self.HEAD_LIMIT:
                raise ValueError("request head too large")
            chunk = await loop.sock_recv(client, 4096)
            if not chunk:
                raise ConnectionError("client closed before the request head ended")
            buffer += chunk
        head, _, rest = buffer.partition(b"\r\n\r\n")
        return head, rest

    @staticmethod
    def _target(head: bytes) -> tuple[str, str, int]:
        """(method, host, port) from a request head; host and port are empty for other methods."""
        line = head.split(b"\r\n", 1)[0].decode("latin-1")
        parts = line.split()
        if len(parts) != 3 or not parts[2].startswith("HTTP/"):
            raise ValueError("malformed request line")
        method, authority = parts[0].upper(), parts[1]
        if method != "CONNECT":
            return method, "", 0
        host, separator, port_text = authority.rpartition(":")
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        if not separator or not host or not port_text.isdigit() or not 0 < int(port_text) < 65536:
            raise ValueError("CONNECT target must be host:port")
        return method, host, int(port_text)

    async def _reply(self, client: socket.socket, status: str, message: str, extra: str = "") -> None:
        body = (message + "\n").encode("utf-8")
        response = (
            f"HTTP/1.1 {status}\r\n{extra}Content-Type: text/plain; charset=utf-8\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
        ).encode("latin-1") + body
        try:
            await asyncio.get_running_loop().sock_sendall(client, response)
        except OSError:
            pass

    async def _connect(self, host: str, port: int) -> tuple[socket.socket, str]:
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        error: OSError | None = None
        for family, kind, protocol, _, address in infos:
            remote = socket.socket(family, kind, protocol)
            remote.setblocking(False)
            try:
                # A black-holed address (IPv6 without a route out, say) must
                # not use up the whole timeout before the next one is tried.
                await asyncio.wait_for(loop.sock_connect(remote, address), self.ADDRESS_TIMEOUT)
            except OSError as exc:
                remote.close()
                error = exc  # TimeoutError is an OSError too
                continue
            except BaseException:
                remote.close()
                raise
            return remote, address[0]
        raise error or OSError(f"no address for {host}")

    async def _serve(self, client: socket.socket) -> None:
        remote: socket.socket | None = None
        try:
            try:
                head, early = await asyncio.wait_for(self._read_head(client), self.HEAD_TIMEOUT)
                method, host, port = self._target(head)
            except (ValueError, UnicodeError):
                await self._reply(client, "400 Bad Request", "Malformed request: expected CONNECT host:port.")
                return
            except (OSError, ConnectionError, asyncio.TimeoutError):
                return
            if method != "CONNECT":
                await self._reply(
                    client,
                    "405 Method Not Allowed",
                    "This is the Heretic WebUI transfer limiter; it only tunnels HTTPS (CONNECT).",
                    "Allow: CONNECT\r\n",
                )
                return
            try:
                remote, address = await asyncio.wait_for(self._connect(host, port), self.CONNECT_TIMEOUT)
            except asyncio.TimeoutError:
                await self._reply(client, "504 Gateway Timeout", f"Connecting to {host}:{port} timed out.")
                return
            except OSError as exc:
                await self._reply(client, "502 Bad Gateway", f"Cannot connect to {host}:{port}: {exc}")
                return
            for sock in (client, remote):
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            limited = not self.is_local(address)
            loop = asyncio.get_running_loop()
            await loop.sock_sendall(client, b"HTTP/1.1 200 Connection established\r\n\r\n")
            if early:
                # Bytes a client sent right behind the request head (an eager
                # TLS ClientHello) belong to the tunnel.
                await loop.sock_sendall(remote, early)
                if limited:
                    self.upload.consume(len(early))
                    self._count_upload(len(early))
            await self._relay(client, remote, limited)
        except (OSError, asyncio.TimeoutError):
            pass
        finally:
            for sock in (client, remote):
                if sock is not None:
                    sock.close()

    async def _relay(self, client: socket.socket, remote: socket.socket, limited: bool) -> None:
        upload = asyncio.ensure_future(
            self._pump(client, remote, self.upload if limited else None, self._count_upload if limited else None)
        )
        download = asyncio.ensure_future(
            self._pump(remote, client, self.download if limited else None, self._count_download if limited else None)
        )
        if limited:
            self.connections += 1
        try:
            # Each pump ends on its source's EOF and half-closes its sink; an
            # error in either one ends the tunnel.
            await asyncio.wait({upload, download}, return_when=asyncio.FIRST_EXCEPTION)
        finally:
            if limited:
                self.connections -= 1
            for task in (upload, download):
                task.cancel()
            await asyncio.gather(upload, download, return_exceptions=True)

    async def _pump(
        self,
        source: socket.socket,
        sink: socket.socket,
        bucket: TokenBucket | None,
        count: Callable[[int], None] | None,
    ) -> None:
        loop = asyncio.get_running_loop()
        while True:
            if bucket is None:
                size, generation = TokenBucket.UNLIMITED_READ, None
            else:
                while (delay := bucket.delay()) > 0:
                    await asyncio.sleep(min(delay, self.MAX_SLEEP))
                size, generation = bucket.read_size()
            data = await loop.sock_recv(source, size)
            if not data:
                try:
                    sink.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                return
            if bucket is not None:
                bucket.consume(len(data), generation)
            if count is not None:
                count(len(data))
            await loop.sock_sendall(sink, data)

    def _count_upload(self, count: int) -> None:
        self.upload_total += count
        self.upload_meter.add(count)

    def _count_download(self, count: int) -> None:
        self.download_total += count
        self.download_meter.add(count)


def reset_http_clients() -> None:
    """Make in-process HTTP clients pick up the current proxy variables.

    huggingface_hub keeps one httpx client, which reads the proxy variables
    when it is created. Dropping it (rather than closing it, which would cut
    downloads that are still streaming through it) makes the next request
    build a new one; the old client is collected once its last response ends.
    urllib's default opener likewise reads them when it is first built.
    """
    try:
        from huggingface_hub.utils import _http
    except ImportError:
        _http = None
    if _http is not None:
        lock = getattr(_http, "_CLIENT_LOCK", None)
        if lock is not None and hasattr(_http, "_GLOBAL_CLIENT"):
            with lock:
                _http._GLOBAL_CLIENT = None
        else:
            from huggingface_hub.utils import close_session

            close_session()
    urllib.request.install_opener(None)


class TransferLimitService:
    """The stored setting, the proxy and the environment variables that route to it."""

    def __init__(
        self,
        path: Path,
        environ: MutableMapping[str, str] | None = None,
        on_route_change: Callable[[], None] = reset_http_clients,
        port: int | None = None,
    ) -> None:
        self.path = path
        self.environ = os.environ if environ is None else environ
        self.on_route_change = on_route_change
        self.port = configured_port(self.environ) if port is None else port
        self.lock = threading.RLock()
        self.proxy: LimitingProxy | None = None
        # Decided once, from the environment the WebUI was started with,
        # before this service sets any variable itself.
        variable = foreign_proxy_variable(self.environ)
        self.unavailable_reason = (
            None
            if variable is None
            else f"容器環境已設定代理伺服器（{variable}），為避免取代它，傳輸限速無法使用。"
        )

    def load(self) -> NetworkLimitSettings:
        with self.lock:
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                return NetworkLimitSettings.model_validate(raw)
            except (OSError, ValueError, TypeError):
                return NetworkLimitSettings()

    def _save(self, settings: NetworkLimitSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(settings.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def update(self, settings: NetworkLimitSettings) -> dict:
        """Apply and store a new setting; raises RuntimeError when it cannot be on."""
        with self.lock:
            if settings.enabled and self.unavailable_reason is not None:
                raise RuntimeError(self.unavailable_reason)
            self._apply(settings)
            self._save(settings)
            return self.status(settings)

    def apply_stored(self) -> None:
        """Bring the proxy and the variables in line with the stored setting."""
        with self.lock:
            self._apply(self.load())

    def _apply(self, settings: NetworkLimitSettings) -> None:
        on = settings.enabled and self.unavailable_reason is None
        if on:
            if self.proxy is None or not self.proxy.running:
                proxy = LimitingProxy(port=self.port)
                proxy.start()
                self.proxy = proxy
            self.proxy.set_limits(
                settings.download_limit_mb_s * MB if settings.download_limit_mb_s else None,
                settings.upload_limit_mb_s * MB if settings.upload_limit_mb_s else None,
            )
        elif self.proxy is not None:
            # The proxy keeps running: tunnels opened while the limit was on,
            # and clients that still hold its address, go on unlimited.
            self.proxy.set_limits(None, None)
        if self.unavailable_reason is not None:
            # The variables belong to the deployment; never touch them.
            return
        if self.proxy is None:
            return  # never switched on in this process: nothing of ours to remove
        changed = False
        for name in ROUTE_VARIABLES:
            if on and self.environ.get(name) != self.proxy.url:
                self.environ[name] = self.proxy.url
                changed = True
            elif not on and self.environ.get(name) == self.proxy.url:
                del self.environ[name]
                changed = True
        if changed:
            self.on_route_change()

    def active(self) -> bool:
        proxy = self.proxy
        return (
            proxy is not None
            and proxy.running
            and self.unavailable_reason is None
            and all(self.environ.get(name) == proxy.url for name in ROUTE_VARIABLES)
        )

    def status(self, settings: NetworkLimitSettings | None = None) -> dict:
        settings = settings or self.load()
        proxy = self.proxy
        running = proxy is not None and proxy.running
        active = self.active()
        return {
            **settings.model_dump(),
            "available": self.unavailable_reason is None,
            "unavailable_reason": self.unavailable_reason,
            "active": active,
            # For a command run inside the container with HTTPS_PROXY set to
            # it by hand; it then shares the same caps.
            "proxy_url": proxy.url if active else None,
            "download_rate_mb_s": round(proxy.download_meter.rate() / MB, 3) if running else 0.0,
            "upload_rate_mb_s": round(proxy.upload_meter.rate() / MB, 3) if running else 0.0,
            "connections": proxy.connections if running else 0,
        }
