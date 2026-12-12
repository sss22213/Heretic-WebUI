"""The transfer speed limit: token bucket, CONNECT proxy, stored setting, endpoints."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import pytest
from pydantic import ValidationError

from app import main as app_main
from app import transfer_limit
from app.transfer_limit import (
    DEFAULT_PORT,
    MB,
    LimitingProxy,
    NetworkLimitSettings,
    RateMeter,
    TokenBucket,
    TransferLimitService,
    configured_port,
    is_local_address,
    reset_http_clients,
)


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


# --- token bucket and rate meter ----------------------------------------------


def test_an_unlimited_bucket_never_waits():
    bucket = TokenBucket(None, clock=FakeClock())
    assert bucket.delay() == 0
    assert bucket.read_size()[0] == TokenBucket.UNLIMITED_READ
    bucket.consume(10 * MB)
    assert bucket.delay() == 0


def test_a_bucket_paces_reads_at_its_rate():
    clock = FakeClock()
    bucket = TokenBucket(100_000, clock=clock)
    size, _ = bucket.read_size()
    assert size == 5_000  # 50 ms of traffic per read
    assert bucket.delay() == pytest.approx(0.05)
    clock.now += 0.051
    assert bucket.delay() == 0
    bucket.consume(size)  # 100 bytes left over
    assert bucket.delay() == pytest.approx(0.049)


def test_a_bucket_holds_the_average_rate_with_overdrawn_reads():
    clock = FakeClock()
    bucket = TokenBucket(250_000, clock=clock)
    start, moved = clock.now, 0
    for step in range(400):
        clock.now += bucket.delay()
        size, generation = bucket.read_size()
        # Every third read returns more than allowed, as concurrent tunnels can.
        count = size * 2 if step % 3 == 0 else size
        bucket.consume(count, generation)
        moved += count
    assert moved / (clock.now - start) == pytest.approx(250_000, rel=0.03)


def test_an_idle_bucket_saves_up_only_two_reads():
    clock = FakeClock()
    bucket = TokenBucket(100_000, clock=clock)
    clock.now += 3600
    bucket.consume(10_000)  # two reads' worth, taken at once
    assert bucket.delay() == pytest.approx(0.05)


def test_a_low_cap_reads_small_pieces_often():
    clock = FakeClock()
    bucket = TokenBucket(0.01 * MB, clock=clock)
    assert bucket.read_size()[0] == TokenBucket.MIN_READ
    clock.now += 1
    bucket.consume(TokenBucket.MIN_READ)
    assert bucket.delay() <= 0.11


def test_lowering_the_cap_does_not_stall_on_old_debt():
    clock = FakeClock()
    bucket = TokenBucket(100 * MB, clock=clock)
    bucket.consume(5 * MB)  # deep in debt at the high rate
    bucket.set_rate(0.01 * MB)
    assert bucket.delay() <= 2 * TokenBucket.MIN_READ / (0.01 * MB) + 1e-9


def test_a_read_sized_before_a_cap_was_set_is_charged_at_most_one_read():
    clock = FakeClock()
    bucket = TokenBucket(None, clock=clock)
    size, generation = bucket.read_size()
    bucket.set_rate(0.01 * MB)
    bucket.consume(size, generation)  # 256 KiB read while there was no cap
    assert bucket.delay() <= 0.21
    # A read sized for the current cap is charged in full.
    size, generation = bucket.read_size()
    bucket.consume(50_000, generation)
    assert bucket.delay() > 5


def test_rate_meter_reports_the_last_two_seconds():
    clock = FakeClock(100.0)
    meter = RateMeter(window=2.0, bins=8, clock=clock)
    for _ in range(20):
        meter.add(25_000)
        clock.now += 0.1
    assert meter.rate() == pytest.approx(250_000, rel=0.15)
    clock.now += 2.5
    assert meter.rate() == 0


@pytest.mark.parametrize(
    "address, local",
    [
        ("127.0.0.1", True), ("10.1.2.3", True), ("172.17.0.1", True), ("192.168.1.10", True),
        ("169.254.169.254", True), ("::1", True), ("fe80::1%eth0", True), ("fd12::1", True),
        ("::ffff:10.0.0.1", True), ("0.0.0.0", True),
        ("8.8.8.8", False), ("18.164.52.1", False), ("2606:4700::1111", False), ("::ffff:8.8.8.8", False),
        ("not-an-address", False),
    ],
)
def test_local_addresses_are_told_apart(address, local):
    assert is_local_address(address) is local


# --- settings validation ------------------------------------------------------


def test_network_settings_default_to_off_without_limits():
    assert NetworkLimitSettings().model_dump() == {
        "enabled": False, "download_limit_mb_s": None, "upload_limit_mb_s": None,
    }


@pytest.mark.parametrize("value", [0.01, 0.5, 125, 10_000])
def test_network_limits_accept_their_range(value):
    settings = NetworkLimitSettings(enabled=True, download_limit_mb_s=value, upload_limit_mb_s=value)
    assert settings.download_limit_mb_s == value


@pytest.mark.parametrize("field", ["download_limit_mb_s", "upload_limit_mb_s"])
@pytest.mark.parametrize("value", [0, 0.009, -1, 10_000.5, float("inf"), float("nan")])
def test_network_limits_are_bounded(field, value):
    with pytest.raises(ValidationError) as error:
        NetworkLimitSettings(**{field: value})
    assert "0.01 與 10000 MB/s" in str(error.value)


# --- the proxy ----------------------------------------------------------------


class Server:
    """A loopback TCP server that runs `handler(connection)` in a thread per connection."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.stopped = threading.Event()
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while not self.stopped.is_set():
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(connection,), daemon=True).start()

    def _handle(self, connection: socket.socket) -> None:
        try:
            self.handler(connection, self.stopped)
        except OSError:
            pass
        finally:
            connection.close()

    def close(self) -> None:
        self.stopped.set()
        self.listener.close()


def echo(connection, stopped):
    while data := connection.recv(65536):
        connection.sendall(data)


def source(connection, stopped):
    chunk = b"x" * 65536
    while not stopped.is_set():
        connection.sendall(chunk)


def make_sink(received: list):
    def sink(connection, stopped):
        while data := connection.recv(65536):
            received.append((time.monotonic(), len(data)))
    return sink


@pytest.fixture
def servers():
    started = []

    def start(handler):
        server = Server(handler)
        started.append(server)
        return server

    yield start
    for server in started:
        server.close()


@pytest.fixture(params=["default", "asyncio"])
def loop_kind(request, monkeypatch):
    if request.param == "asyncio":
        monkeypatch.setattr(transfer_limit, "_new_event_loop", asyncio.new_event_loop)
    return request.param


@pytest.fixture
def proxies():
    started = []

    def start(**kwargs):
        proxy = LimitingProxy(**kwargs)
        proxy.start()
        started.append(proxy)
        return proxy

    yield start
    for proxy in started:
        proxy.stop()


def internet(proxies):
    """A proxy that treats the loopback test servers as internet hosts."""
    return proxies(is_local=lambda address: False)


def read_head(sock: socket.socket) -> bytes:
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = sock.recv(1)
        if not chunk:
            break
        head += chunk
    return head


def tunnel(proxy: LimitingProxy, port: int, early: bytes = b"") -> socket.socket:
    sock = socket.create_connection(("127.0.0.1", proxy.port), timeout=5)
    sock.sendall(f"CONNECT 127.0.0.1:{port} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode() + early)
    assert read_head(sock).startswith(b"HTTP/1.1 200")
    return sock


def receive_for(sock: socket.socket, seconds: float) -> list[tuple[float, int]]:
    """(arrival time, size) of every read within about `seconds`."""
    arrivals, deadline = [], time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        sock.settimeout(left)
        try:
            data = sock.recv(65536)
        except TimeoutError:
            break
        if not data:
            break
        arrivals.append((time.monotonic(), len(data)))
    return arrivals


def received(arrivals) -> int:
    return sum(count for _, count in arrivals)


def rate(arrivals, since: float) -> float:
    """Bytes per second from `since` to the last arrival.

    Measured over the time that really passed, so a test thread the machine
    was slow to schedule does not read as a rate change. The caps the tests
    compare with are kept far apart (and far from no cap at all), so the
    margins can be wide on both sides.
    """
    if not arrivals:
        return 0.0
    return received(arrivals) / max(arrivals[-1][0] - since, 1e-3)


def wait_until(condition, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def test_a_tunnel_relays_both_ways_and_passes_half_closes(loop_kind, proxies, servers):
    proxy = proxies()
    server = servers(echo)
    payload = os.urandom(1_500_000)
    # Bytes sent right behind the request head go through as well.
    sock = tunnel(proxy, server.port, early=payload[:1000])
    sender = threading.Thread(target=lambda: (sock.sendall(payload[1000:]), sock.shutdown(socket.SHUT_WR)))
    sender.start()
    received = bytearray()
    while data := sock.recv(65536):
        received += data
    sender.join()
    assert bytes(received) == payload
    sock.close()


def test_the_proxy_refuses_anything_but_connect(loop_kind, proxies):
    proxy = proxies()
    for request, status in (
        (b"GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\n\r\n", b"405"),
        (b"POST / HTTP/1.1\r\nContent-Length: 0\r\n\r\n", b"405"),
        (b"CONNECT example.com HTTP/1.1\r\n\r\n", b"400"),
        (b"CONNECT example.com:99999 HTTP/1.1\r\n\r\n", b"400"),
        (b"not http at all\r\n\r\n", b"400"),
    ):
        with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as sock:
            sock.sendall(request)
            response = b""
            while data := sock.recv(4096):
                response += data
        assert response.startswith(b"HTTP/1.1 " + status)
        if status == b"405":
            assert b"Allow: CONNECT" in response and b"CONNECT" in response.split(b"\r\n\r\n", 1)[1]


def test_the_proxy_reports_an_unreachable_target(proxies):
    proxy = proxies()
    closed = socket.create_server(("127.0.0.1", 0))
    port = closed.getsockname()[1]
    closed.close()
    with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as sock:
        sock.sendall(f"CONNECT 127.0.0.1:{port} HTTP/1.1\r\n\r\n".encode())
        assert read_head(sock).startswith(b"HTTP/1.1 502")


def test_the_proxy_listens_on_loopback_only(proxies):
    proxy = proxies()
    assert proxy.url == f"http://127.0.0.1:{proxy.port}"
    assert proxy._listener.getsockname()[0] == "127.0.0.1"


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as probe:
        return probe.getsockname()[1]


def test_the_proxy_takes_the_port_it_is_given(proxies):
    port = free_port()
    assert proxies(port=port).port == port


def test_a_busy_port_falls_back_to_a_free_one(proxies):
    with socket.create_server(("127.0.0.1", 0)) as holder:
        taken = holder.getsockname()[1]
        proxy = proxies(port=taken)
        assert proxy.port not in (taken, 0) and proxy.running


@pytest.mark.parametrize(
    "value, port",
    [(None, DEFAULT_PORT), ("", DEFAULT_PORT), ("19090", 19090), (" 0 ", 0),
     ("70000", DEFAULT_PORT), ("-1", DEFAULT_PORT), ("http", DEFAULT_PORT)],
)
def test_the_port_comes_from_the_environment(value, port):
    environ = {} if value is None else {"TRANSFER_LIMIT_PORT": value}
    assert configured_port(environ) == port
    assert DEFAULT_PORT == 18080


def test_the_service_starts_the_proxy_on_its_port(tmp_path):
    port = free_port()
    service = TransferLimitService(
        tmp_path / "network_limit.json", environ={"TRANSFER_LIMIT_PORT": str(port)}, on_route_change=Recorder()
    )
    try:
        status = service.update(NetworkLimitSettings(enabled=True))
        assert status["proxy_url"] == f"http://127.0.0.1:{port}" == service.environ["HTTPS_PROXY"]
    finally:
        service.proxy.stop()


def test_the_download_cap_holds(proxies, servers):
    proxy = internet(proxies)
    proxy.set_limits(1 * MB, None)
    sock = tunnel(proxy, servers(source).port)
    sock.recv(1)
    since = time.monotonic()
    arrivals = receive_for(sock, 1.0)
    sock.close()
    # Unlimited, loopback moves hundreds of MB/s.
    assert 0.5 * MB <= rate(arrivals, since) <= 1.35 * MB
    assert proxy.download_total >= received(arrivals)


def test_the_upload_cap_holds(proxies, servers):
    proxy = internet(proxies)
    proxy.set_limits(None, 1 * MB)
    arrivals: list = []
    sock = tunnel(proxy, servers(make_sink(arrivals)).port)
    stop = threading.Event()

    def send():
        chunk = b"u" * 65536
        try:
            while not stop.is_set():
                sock.sendall(chunk)
        except OSError:
            pass

    sender = threading.Thread(target=send, daemon=True)
    sender.start()
    assert wait_until(lambda: arrivals)
    since = arrivals[0][0]
    time.sleep(1.0)
    stop.set()
    sink_side = [arrival for arrival in list(arrivals) if arrival[0] > since]
    sock.close()
    assert 0.5 * MB <= rate(sink_side, since) <= 1.35 * MB
    # The sender is held back by TCP, not buffered without end in the proxy.
    assert proxy.upload_total <= 2 * MB


def test_the_cap_is_a_total_across_tunnels(proxies, servers):
    proxy = internet(proxies)
    proxy.set_limits(1 * MB, None)
    server = servers(source)
    socks = [tunnel(proxy, server.port) for _ in range(3)]
    assert wait_until(lambda: proxy.connections == 3)
    results: list = [[] for _ in socks]
    since = time.monotonic()

    def read(index):
        results[index] = receive_for(socks[index], 1.0)

    readers = [threading.Thread(target=read, args=(index,)) for index in range(len(socks))]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join()
    for sock in socks:
        sock.close()
    # Three tunnels, one cap (not three); every tunnel gets a share.
    merged = sorted(arrival for result in results for arrival in result)
    assert 0.5 * MB <= rate(merged, since) <= 1.4 * MB
    assert all(received(result) > 0.05 * MB for result in results)
    assert wait_until(lambda: proxy.connections == 0)


def test_a_changed_cap_reaches_a_running_transfer(proxies, servers):
    proxy = internet(proxies)
    proxy.set_limits(0.25 * MB, None)
    sock = tunnel(proxy, servers(source).port)
    sock.recv(1)
    since = time.monotonic()
    slow = rate(receive_for(sock, 0.6), since)
    proxy.set_limits(2 * MB, None)
    receive_for(sock, 0.1)
    since = time.monotonic()
    fast = rate(receive_for(sock, 0.6), since)
    proxy.set_limits(0.05 * MB, None)
    receive_for(sock, 0.15)
    since = time.monotonic()
    lowered = receive_for(sock, 0.6)
    sock.close()
    assert slow <= 0.4 * MB
    assert 1 * MB <= fast <= 2.7 * MB
    # Lowered at once, and still flowing rather than paying off a debt run up
    # at the higher cap.
    assert lowered and rate(lowered, since) <= 0.1 * MB


def test_removing_the_cap_lets_a_running_transfer_go_unlimited(proxies, servers):
    proxy = internet(proxies)
    proxy.set_limits(0.2 * MB, None)
    sock = tunnel(proxy, servers(source).port)
    sock.recv(1)
    proxy.set_limits(None, None)
    receive_for(sock, 0.1)
    assert received(receive_for(sock, 0.3)) > 1 * MB
    sock.close()


def test_a_low_cap_trickles_steadily(proxies, servers):
    proxy = internet(proxies)
    proxy.set_limits(0.01 * MB, None)
    sock = tunnel(proxy, servers(source).port)
    sock.recv(1)
    since = time.monotonic()
    arrivals = receive_for(sock, 1.5)
    sock.close()
    assert 0.005 * MB <= rate(arrivals, since) <= 0.015 * MB
    # Small pieces close together: a stall or a burst of seconds would show
    # as a long gap or one read of tens of kB.
    times = [since] + [at for at, _ in arrivals]
    assert max(later - earlier for earlier, later in zip(times, times[1:])) < 0.6
    assert max(count for _, count in arrivals) <= 8 * 1024


def test_local_destinations_are_relayed_without_limit_or_count(proxies, servers):
    proxy = proxies()  # loopback counts as local
    proxy.set_limits(0.01 * MB, 0.01 * MB)
    sock = tunnel(proxy, servers(source).port)
    assert received(receive_for(sock, 0.3)) > 1 * MB
    assert proxy.connections == 0
    sock.close()
    assert proxy.download_total == 0 and proxy.download_meter.rate() == 0


def test_the_proxy_counts_tunnels_and_rates(proxies, servers):
    proxy = internet(proxies)
    proxy.set_limits(0.5 * MB, None)
    sock = tunnel(proxy, servers(source).port)
    assert wait_until(lambda: proxy.connections == 1)
    receive_for(sock, 0.8)
    # Averaged over two seconds, of which 0.8 carried traffic.
    assert 0.05 * MB < proxy.download_meter.rate() < 0.7 * MB
    sock.close()
    assert wait_until(lambda: proxy.connections == 0)


# --- the service: stored setting and environment variables --------------------


class Recorder:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1


@pytest.fixture
def services(tmp_path):
    started = []

    def make(environ=None, path=None):
        service = TransferLimitService(
            path or tmp_path / "network_limit.json",
            environ={} if environ is None else environ,
            on_route_change=Recorder(),
            port=0,
        )
        started.append(service)
        return service

    yield make
    for service in started:
        if service.proxy is not None:
            service.proxy.stop()


STATUS_KEYS = {
    "enabled", "download_limit_mb_s", "upload_limit_mb_s", "available", "unavailable_reason",
    "active", "proxy_url", "download_rate_mb_s", "upload_rate_mb_s", "connections",
}


def test_the_status_starts_off(services):
    service = services()
    status = service.status()
    assert set(status) == STATUS_KEYS
    assert status == {
        "enabled": False, "download_limit_mb_s": None, "upload_limit_mb_s": None,
        "available": True, "unavailable_reason": None, "active": False, "proxy_url": None,
        "download_rate_mb_s": 0.0, "upload_rate_mb_s": 0.0, "connections": 0,
    }
    assert service.proxy is None


def test_switching_on_routes_through_the_proxy_and_is_stored(services, tmp_path):
    environ = {"PATH": "/usr/bin", "NO_PROXY": "localhost"}
    service = services(environ)
    status = service.update(NetworkLimitSettings(enabled=True, download_limit_mb_s=12.5, upload_limit_mb_s=None))
    url = service.proxy.url
    assert environ["HTTPS_PROXY"] == environ["https_proxy"] == url
    assert "HTTP_PROXY" not in environ and "http_proxy" not in environ
    assert service.on_route_change.calls == 1
    assert status["active"] is True and status["enabled"] is True and status["download_limit_mb_s"] == 12.5
    assert status["proxy_url"] == url
    assert service.proxy.download.rate == 12.5 * MB and service.proxy.upload.rate is None
    stored = json.loads((tmp_path / "network_limit.json").read_text(encoding="utf-8"))
    assert stored == {"enabled": True, "download_limit_mb_s": 12.5, "upload_limit_mb_s": None}

    # New numbers reach the running proxy without a new route.
    service.update(NetworkLimitSettings(enabled=True, download_limit_mb_s=0.5, upload_limit_mb_s=2))
    assert service.proxy.url == url
    assert service.proxy.download.rate == 0.5 * MB and service.proxy.upload.rate == 2 * MB
    assert service.on_route_change.calls == 1


def test_switching_off_removes_the_route_and_lifts_the_caps(services):
    environ: dict = {}
    service = services(environ)
    service.update(NetworkLimitSettings(enabled=True, download_limit_mb_s=1, upload_limit_mb_s=1))
    proxy = service.proxy
    status = service.update(NetworkLimitSettings(enabled=False, download_limit_mb_s=1, upload_limit_mb_s=1))
    assert "HTTPS_PROXY" not in environ and "https_proxy" not in environ
    assert service.on_route_change.calls == 2
    assert status["active"] is False and status["enabled"] is False and status["proxy_url"] is None
    # Still running, so tunnels and clients that hold its address go on, unlimited.
    assert proxy.running and proxy.download.rate is None and proxy.upload.rate is None
    # Back on: the same proxy, the stored limits again.
    service.update(NetworkLimitSettings(enabled=True, download_limit_mb_s=3, upload_limit_mb_s=None))
    assert service.proxy is proxy and environ["HTTPS_PROXY"] == proxy.url
    assert proxy.download.rate == 3 * MB


def test_the_stored_setting_is_applied_on_startup(services, tmp_path):
    services().update(NetworkLimitSettings(enabled=True, download_limit_mb_s=4, upload_limit_mb_s=0.25))
    environ: dict = {}
    restarted = services(environ)
    assert environ == {} and restarted.proxy is None  # nothing happens before startup
    restarted.apply_stored()
    assert environ["HTTPS_PROXY"] == restarted.proxy.url
    assert restarted.proxy.download.rate == 4 * MB and restarted.proxy.upload.rate == 0.25 * MB
    assert restarted.status()["active"] is True


def test_a_stored_off_setting_starts_nothing(services):
    services().update(NetworkLimitSettings(enabled=False, download_limit_mb_s=4))
    environ = {"HTTPS_PROXY_UNRELATED": "x"}
    restarted = services(environ)
    restarted.apply_stored()
    assert restarted.proxy is None and environ == {"HTTPS_PROXY_UNRELATED": "x"}
    assert restarted.status()["download_limit_mb_s"] == 4


def test_a_damaged_setting_file_reads_as_off(services, tmp_path):
    path = tmp_path / "network_limit.json"
    for content in ("{not json", json.dumps({"enabled": True, "download_limit_mb_s": -3}), "[]"):
        path.write_text(content, encoding="utf-8")
        service = services(path=path)
        assert service.load() == NetworkLimitSettings()
        service.apply_stored()
        assert service.proxy is None


@pytest.mark.parametrize("variable", ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"])
def test_a_proxy_of_the_deployment_makes_the_limit_unavailable(services, variable):
    environ = {variable: "http://proxy.example:3128"}
    service = services(environ)
    status = service.status()
    assert status["available"] is False and status["active"] is False and status["proxy_url"] is None
    assert variable in status["unavailable_reason"]
    with pytest.raises(RuntimeError):
        service.update(NetworkLimitSettings(enabled=True))
    # Off, and the limits, can still be stored.
    status = service.update(NetworkLimitSettings(enabled=False, upload_limit_mb_s=3))
    assert status["upload_limit_mb_s"] == 3
    assert environ == {variable: "http://proxy.example:3128"} and service.proxy is None


def test_a_stored_on_setting_stays_stored_when_the_limit_became_unavailable(services, tmp_path):
    services().update(NetworkLimitSettings(enabled=True, download_limit_mb_s=2))
    environ = {"HTTPS_PROXY": "http://proxy.example:3128"}
    restarted = services(environ)
    restarted.apply_stored()
    status = restarted.status()
    assert status["enabled"] is True and status["available"] is False and status["active"] is False
    assert environ == {"HTTPS_PROXY": "http://proxy.example:3128"} and restarted.proxy is None
    status = restarted.update(NetworkLimitSettings(enabled=False, download_limit_mb_s=2))
    assert status["enabled"] is False


def test_no_proxy_alone_does_not_count_as_a_proxy(services):
    assert services({"NO_PROXY": "*", "no_proxy": "localhost"}).status()["available"] is True


PROXY_VARIABLES = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")


@pytest.fixture
def clean_proxy_environment():
    saved = {name: os.environ.pop(name) for name in PROXY_VARIABLES if name in os.environ}
    yield
    for name in PROXY_VARIABLES:
        os.environ.pop(name, None)
    os.environ.update(saved)


def test_subprocesses_started_while_on_inherit_the_route(clean_proxy_environment, tmp_path):
    service = TransferLimitService(tmp_path / "network_limit.json", on_route_change=Recorder(), port=0)
    try:
        service.update(NetworkLimitSettings(enabled=True, download_limit_mb_s=1))
        url = service.proxy.url
        probe = [sys.executable, "-c", "import os; print(os.environ.get('HTTPS_PROXY'), os.environ.get('HTTP_PROXY'))"]
        # Popen without env= (merges, conversions, slot builds) and the copied
        # environments of jobs and evaluations both carry it.
        assert subprocess.run(probe, capture_output=True, text=True).stdout.split() == [url, "None"]
        assert app_main.job_environment(None)["HTTPS_PROXY"] == url
        assert app_main.job_environment(None)["https_proxy"] == url
        service.update(NetworkLimitSettings(enabled=False, download_limit_mb_s=1))
        assert subprocess.run(probe, capture_output=True, text=True).stdout.split() == ["None", "None"]
        assert "HTTPS_PROXY" not in app_main.job_environment(None)
    finally:
        if service.proxy is not None:
            service.proxy.stop()


def test_resetting_clients_drops_the_hugging_face_client_without_closing_it():
    from huggingface_hub.utils import _http, get_session

    client = get_session()
    urllib.request.install_opener(urllib.request.build_opener())
    reset_http_clients()
    assert _http._GLOBAL_CLIENT is None
    assert urllib.request._opener is None
    # A download still streaming through the old client is not cut off.
    assert client.is_closed is False
    fresh = get_session()
    assert fresh is not client
    client.close()


# --- the endpoints ------------------------------------------------------------


@pytest.fixture
def network_client(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    def use(environ=None):
        service = TransferLimitService(
            tmp_path / "network_limit.json",
            environ={} if environ is None else environ,
            on_route_change=Recorder(),
            port=0,
        )
        monkeypatch.setattr(app_main, "transfer_limit", service)
        created.append(service)
        return TestClient(app_main.app), service

    created: list = []
    yield use
    for service in created:
        if service.proxy is not None:
            service.proxy.stop()


def test_the_network_endpoints_read_and_store_the_setting(network_client, tmp_path):
    client, service = network_client()
    response = client.get("/api/settings/network")
    assert response.status_code == 200 and set(response.json()) == STATUS_KEYS
    response = client.put(
        "/api/settings/network", json={"enabled": True, "download_limit_mb_s": 25, "upload_limit_mb_s": None}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is True and body["active"] is True and body["download_limit_mb_s"] == 25
    assert body["proxy_url"] == service.proxy.url
    assert service.environ["HTTPS_PROXY"] == service.proxy.url
    assert client.get("/api/settings/network").json()["download_limit_mb_s"] == 25
    assert json.loads((tmp_path / "network_limit.json").read_text(encoding="utf-8"))["enabled"] is True
    response = client.put(
        "/api/settings/network", json={"enabled": False, "download_limit_mb_s": None, "upload_limit_mb_s": None}
    )
    assert response.status_code == 200 and response.json()["active"] is False
    assert "HTTPS_PROXY" not in service.environ


def test_the_network_endpoint_refuses_out_of_bounds_limits(network_client, tmp_path):
    client, _ = network_client()
    response = client.put(
        "/api/settings/network", json={"enabled": True, "download_limit_mb_s": 0.001, "upload_limit_mb_s": None}
    )
    assert response.status_code == 422
    assert "下載速度上限必須介於 0.01 與 10000 MB/s 之間" in response.text
    response = client.put(
        "/api/settings/network", json={"enabled": True, "download_limit_mb_s": None, "upload_limit_mb_s": 20000}
    )
    assert response.status_code == 422 and "上傳速度上限" in response.text
    assert not (tmp_path / "network_limit.json").exists()


def test_the_network_endpoint_answers_409_when_unavailable(network_client):
    client, service = network_client({"HTTPS_PROXY": "http://proxy.example:3128"})
    status = client.get("/api/settings/network").json()
    assert status["available"] is False and status["unavailable_reason"]
    response = client.put(
        "/api/settings/network", json={"enabled": True, "download_limit_mb_s": 5, "upload_limit_mb_s": None}
    )
    assert response.status_code == 409 and response.json()["detail"] == status["unavailable_reason"]
    response = client.put(
        "/api/settings/network", json={"enabled": False, "download_limit_mb_s": 5, "upload_limit_mb_s": None}
    )
    assert response.status_code == 200 and response.json()["download_limit_mb_s"] == 5
    assert service.environ == {"HTTPS_PROXY": "http://proxy.example:3128"}


def test_the_app_applies_the_stored_limit_on_startup(monkeypatch):
    from fastapi.testclient import TestClient

    calls = []
    monkeypatch.setattr(app_main, "transfer_limit", type("Stub", (), {"apply_stored": lambda self: calls.append(1)})())
    with TestClient(app_main.app):
        assert calls == [1]
