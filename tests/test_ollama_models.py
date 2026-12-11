"""The Ollama model manager: its deadline in every way a server can fail,
what it makes of Ollama's answers, and when it refuses to delete."""

import asyncio
import json
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import app.ollama_models as ollama_models
from app.ollama_models import (
    OllamaModelService,
    OllamaTarget,
    canonical_model_name,
    summarize_models,
    timeouts_from_env,
)

# Every failure case must come back within its deadline plus this.
MARGIN = 0.75
DEADLINE = 1.0
FAST = {"list": DEADLINE, "show": DEADLINE, "delete": DEADLINE}


def run(coroutine):
    return asyncio.run(coroutine)


def timed(coroutine):
    started = time.monotonic()
    result = asyncio.run(coroutine)
    return result, time.monotonic() - started


TAGS = {
    "models": [
        {
            "name": "qwen3:8b",
            "model": "qwen3:8b",
            "modified_at": "2026-12-01T10:00:00Z",
            "size": 5_000_000_000,
            "digest": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "details": {
                "parent_model": "",
                "format": "gguf",
                "family": "qwen3",
                "families": ["qwen3"],
                "parameter_size": "8.2B",
                "quantization_level": "Q4_K_M",
                "context_length": 40960,
            },
            "capabilities": ["completion", "tools"],
        },
        {
            "name": "user/abliterated:latest",
            "model": "user/abliterated:latest",
            "modified_at": "2026-12-02T10:00:00Z",
            "size": 2_000_000_000,
            "digest": "sha256:fedcba9876543210",
            "details": {"format": "gguf", "family": "llama", "parameter_size": "3B",
                        "quantization_level": "Q8_0", "parent_model": "llama3.2:3b"},
        },
        "not a model",
        {"size": 1},
    ]
}
PS = {
    "models": [
        {"name": "qwen3:8b", "model": "qwen3:8b", "size": 6_000_000_000, "size_vram": 5_500_000_000,
         "expires_at": "2026-12-11T10:05:00Z", "context_length": 8192,
         "digest": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
    ]
}
SHOW = {
    "license": "L" * 5000,
    "parameters": "stop \"<|im_end|>\"\ntemperature 0.7",
    "template": "{{ .Prompt }}",
    "system": "You are <b>helpful</b>.",
    "details": {"parent_model": "", "format": "gguf", "family": "qwen3", "families": ["qwen3"],
                "parameter_size": "8.2B", "quantization_level": "Q4_K_M"},
    "model_info": {
        "general.architecture": "qwen3",
        "general.basename": "Qwen3",
        "general.parameter_count": 8190735360,
        "general.base_model.count": 1,
        "general.base_model.0.name": "Qwen3 8B Base",
        "general.base_model.0.organization": "Qwen",
        "qwen3.context_length": 40960,
        "qwen3.embedding_length": 4096,
    },
    "capabilities": ["completion", "tools", "thinking"],
    "modified_at": "2026-12-01T10:00:00Z",
}


class FakeOllama:
    """A local Ollama stand-in that records what it was asked."""

    def __init__(self, routes=None):
        self.requests = []
        self.routes = {
            ("GET", "/api/tags"): (200, TAGS),
            ("GET", "/api/ps"): (200, PS),
            ("GET", "/api/version"): (200, {"version": "0.40.21"}),
            ("POST", "/api/show"): (200, SHOW),
            ("DELETE", "/api/delete"): (200, None),
        }
        self.routes.update(routes or {})
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                fake.requests.append((self.command, self.path, json.loads(body) if body else None))
                route = fake.routes.get((self.command, self.path), (404, {"error": "not found"}))
                if callable(route):
                    route = route(self)
                    if route is None:
                        return
                status, payload = route
                if isinstance(payload, bytes):
                    data, kind = payload, "text/html"
                elif payload is None:
                    data, kind = b"", "text/plain"
                else:
                    data, kind = json.dumps(payload).encode(), "application/json"
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_DELETE = _handle

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def paths(self, method=None):
        return [path for command, path, _ in self.requests if method in (None, command)]


@contextmanager
def raw_server(behavior):
    """A TCP server that runs `behavior(connection, stop)` for each client."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    listener.settimeout(0.2)
    stop = threading.Event()
    connections = []

    def serve():
        while not stop.is_set():
            try:
                connection, _ = listener.accept()
            except (TimeoutError, OSError):
                continue
            connections.append(connection)
            threading.Thread(target=behavior, args=(connection, stop), daemon=True).start()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        stop.set()
        thread.join(timeout=2)
        for connection in connections:
            connection.close()
        listener.close()


def never_answer(connection, stop):
    stop.wait(30)


def trickle_status_line(connection, stop):
    # The status line and headers never end: a byte at a time, forever.
    try:
        connection.sendall(b"HTTP/1.1 200 OK\r\n")
        while not stop.wait(0.05):
            connection.sendall(b"X")
    except OSError:
        pass


def trickle_body(connection, stop):
    # Complete headers, then a chunked body that never ends.
    try:
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n")
        while not stop.wait(0.05):
            connection.sendall(b"1\r\n \r\n")
    except OSError:
        pass


def close_at_once(connection, _stop):
    connection.close()


def unused_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def service(url, **kwargs):
    kwargs.setdefault("timeouts", FAST)
    return OllamaModelService(url, **kwargs)


def assert_unreachable_in_time(result, elapsed, *reasons):
    assert result["status"] == "unreachable", result
    if reasons:
        assert result["reason"] in reasons, result
    assert elapsed < DEADLINE + MARGIN, elapsed
    assert result["message"]


# --- timeouts -----------------------------------------------------------------


def test_timeouts_default_and_follow_the_environment():
    assert timeouts_from_env({}) == {"list": 5.0, "show": 8.0, "delete": 30.0}
    assert timeouts_from_env({
        "OLLAMA_MANAGER_LIST_TIMEOUT": "2.5",
        "OLLAMA_MANAGER_SHOW_TIMEOUT": "nonsense",
        "OLLAMA_MANAGER_DELETE_TIMEOUT": "0",
    }) == {"list": 2.5, "show": 8.0, "delete": 30.0}
    clamped = timeouts_from_env({"OLLAMA_MANAGER_LIST_TIMEOUT": "0.01", "OLLAMA_MANAGER_SHOW_TIMEOUT": "1e9"})
    assert clamped["list"] == 0.5 and clamped["show"] == 600.0


def test_connection_refused_is_not_reachable_at_once():
    result, elapsed = timed(service(f"http://127.0.0.1:{unused_port()}").list_models(None))
    assert_unreachable_in_time(result, elapsed, "refused")
    assert result["phase"] == "connect"
    assert elapsed < 0.5


def test_unroutable_address_is_cut_off_at_the_deadline():
    # TEST-NET/private space nothing answers on; a host without a route to it
    # fails at once, one with a default route waits for the SYN to time out.
    result, elapsed = timed(service("http://10.255.255.1:11434").list_models(None))
    assert_unreachable_in_time(result, elapsed, "timeout", "network")


def test_name_that_does_not_resolve_is_not_reachable(monkeypatch):
    def fail(host, port):
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    monkeypatch.setattr(ollama_models, "_resolve", fail)
    result, elapsed = timed(service("http://ollama.example:11434").list_models(None))
    assert_unreachable_in_time(result, elapsed, "dns")
    assert result["phase"] == "resolve"


def test_reserved_invalid_name_does_not_resolve():
    # RFC 6761: .invalid never resolves; the local resolver answers at once.
    result, elapsed = timed(service("http://ollama.invalid:11434").list_models(None))
    assert_unreachable_in_time(result, elapsed, "dns", "timeout")


def test_name_resolution_that_hangs_is_abandoned_and_not_retried(monkeypatch):
    release = threading.Event()
    calls = []

    def hang(host, port):
        calls.append(host)
        release.wait(30)
        raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")

    monkeypatch.setattr(ollama_models, "_resolve", hang)
    manager = service("http://slow-dns.example:11434")
    try:
        result, elapsed = timed(manager.list_models(None))
        assert_unreachable_in_time(result, elapsed, "timeout")
        assert result["phase"] == "resolve"
        # The worker cannot be interrupted, so the address now answers at once
        # without starting another one.
        time.sleep(ollama_models.STUCK_AFTER)
        again, elapsed = timed(manager.list_models(None))
        assert again["status"] == "unreachable" and again["reason"] == "stuck"
        assert elapsed < 0.2
        details, elapsed = timed(manager.show_model(None, "qwen3:8b"))
        assert details["reason"] == "stuck" and elapsed < 0.2
        assert calls == ["slow-dns.example"]
        assert manager.live_workers() == 1
    finally:
        release.set()
    for _ in range(50):
        if manager.live_workers() == 0:
            break
        time.sleep(0.05)
    assert manager.live_workers() == 0


def test_an_address_whose_socket_cannot_be_created_is_skipped(monkeypatch):
    # A family the kernel lacks (IPv6 disabled) fails at socket(), as does a
    # process out of descriptors: that address is unusable, the call is not a 500.
    unsupported = 9999  # EAFNOSUPPORT, like AF_INET6 with IPv6 off

    with FakeOllama() as fake:
        port = int(fake.url.rsplit(":", 1)[1])
        addresses = [(unsupported, socket.SOCK_STREAM, 0, "", ("::1", port, 0, 0))]
        monkeypatch.setattr(ollama_models, "_resolve", lambda host, port_: list(addresses))
        result, elapsed = timed(service(fake.url).list_models(None))
        assert_unreachable_in_time(result, elapsed, "network")
        assert result["phase"] == "connect"
        status, body = run(service(fake.url).delete_model(None, "qwen3:8b"))
        assert status == 503 and body["status"] == "unreachable"
        assert fake.requests == []
        # The next address (IPv4 after IPv6) is still tried.
        addresses.append((socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", port)))
        assert run(service(fake.url).list_models(None))["status"] == "ok"


def test_server_that_accepts_and_never_answers_is_cut_off():
    with raw_server(never_answer) as url:
        result, elapsed = timed(service(url).list_models(None))
    assert_unreachable_in_time(result, elapsed, "timeout")
    assert result["phase"] == "receive"
    assert elapsed >= DEADLINE - 0.05


@pytest.mark.parametrize("behavior", [trickle_status_line, trickle_body])
def test_server_that_trickles_bytes_forever_is_cut_off(behavior):
    with raw_server(behavior) as url:
        result, elapsed = timed(service(url).list_models(None))
    assert_unreachable_in_time(result, elapsed, "timeout")
    assert result["phase"] == "receive"


def test_server_that_closes_without_answering_is_not_reachable():
    with raw_server(close_at_once) as url:
        result, elapsed = timed(service(url).list_models(None))
    assert_unreachable_in_time(result, elapsed, "closed", "network")


def test_non_json_reply_is_an_answer_error_not_unreachable():
    with FakeOllama({("GET", "/api/tags"): (200, b"<html>router login</html>")}) as fake:
        result, elapsed = timed(service(fake.url).list_models(None))
    assert result["status"] == "error"
    assert "JSON" in result["message"]
    assert elapsed < DEADLINE + MARGIN


def test_error_reply_carries_ollamas_message():
    with FakeOllama({("GET", "/api/tags"): (500, {"error": "disk on fire"})}) as fake:
        result, elapsed = timed(service(fake.url).list_models(None))
    assert result["status"] == "error"
    assert result["http_status"] == 500
    assert "disk on fire" in result["message"]
    assert elapsed < DEADLINE + MARGIN


def test_show_and_delete_have_their_own_deadline():
    with raw_server(never_answer) as url:
        manager = service(url, timeouts={"list": 5.0, "show": 0.6, "delete": 0.8})
        details, elapsed = timed(manager.show_model(None, "qwen3:8b"))
        assert details["status"] == "unreachable" and elapsed < 0.6 + MARGIN
        (status, body), elapsed = timed(manager.delete_model(None, "qwen3:8b"))
        assert status == 503 and body["status"] == "unreachable" and elapsed < 0.8 + MARGIN


def test_busy_workers_answer_at_once_instead_of_queueing():
    with raw_server(never_answer) as stalled, FakeOllama() as fake:
        manager = service(stalled, max_workers=1, timeouts={"list": 2.0, "show": 2.0, "delete": 2.0})

        async def scenario():
            first = asyncio.create_task(manager.list_models(None))
            await asyncio.sleep(0.2)
            started = time.monotonic()
            second = await manager.list_models(fake.url)
            elapsed = time.monotonic() - started
            return await first, second, elapsed

        first, second, elapsed = run(scenario())
    assert first["status"] == "unreachable" and first["reason"] == "timeout"
    assert second["status"] == "unreachable" and second["reason"] == "busy"
    assert elapsed < 0.2
    assert fake.requests == []


def test_the_same_question_shares_one_worker():
    def slow_tags(handler):
        time.sleep(0.3)
        return 200, TAGS

    with FakeOllama({("GET", "/api/tags"): slow_tags}) as fake:
        manager = service(fake.url)

        async def scenario():
            return await asyncio.gather(*(manager.list_models(None) for _ in range(5)))

        results = run(scenario())
    assert all(result["status"] == "ok" and result["count"] == 2 for result in results)
    assert fake.paths("GET").count("/api/tags") == 1


def test_a_stalled_call_leaves_the_event_loop_free():
    with raw_server(never_answer) as url:
        manager = service(url)

        async def scenario():
            ticks = 0
            call = asyncio.create_task(manager.list_models(None))
            while not call.done():
                await asyncio.sleep(0.01)
                ticks += 1
            return await call, ticks

        result, ticks = run(scenario())
    assert result["status"] == "unreachable"
    # About 100 ticks fit into the second the call waits; a blocked loop gets none.
    assert ticks > 50


# --- what the answers say ------------------------------------------------------


def test_list_joins_tags_with_loaded_models_and_version():
    in_use = {"user/abliterated": "LoRA 匯入任務以此模型為基底"}
    with FakeOllama() as fake:
        result = run(service(fake.url, in_use=lambda: in_use).list_models(None))
    assert result["status"] == "ok"
    assert result["version"] == "0.40.21"
    assert result["base_url"] == fake.url
    assert result["count"] == 2
    assert result["total_size"] == 7_000_000_000
    assert result["loaded_count"] == 1 and result["loaded_known"] is True
    assert result["vram_total"] == 5_500_000_000
    assert result["warnings"] == []
    first, second = result["models"]
    assert first["name"] == "qwen3:8b"
    assert first["short_digest"] == "0123456789ab"
    assert (first["family"], first["parameter_size"], first["quantization_level"], first["format"]) == (
        "qwen3", "8.2B", "Q4_K_M", "gguf"
    )
    assert first["loaded"] is True and first["size_vram"] == 5_500_000_000
    assert first["expires_at"] == "2026-12-11T10:05:00Z"
    assert first["capabilities"] == ["completion", "tools"]
    assert first["in_use"] is None
    assert second["loaded"] is False and second["size_vram"] is None
    assert second["parent_model"] == "llama3.2:3b"
    assert second["in_use"] == "LoRA 匯入任務以此模型為基底"


def test_list_keeps_the_models_when_ps_and_version_fail():
    with FakeOllama({
        ("GET", "/api/ps"): (500, {"error": "boom"}),
        ("GET", "/api/version"): (200, b"nope"),
    }) as fake:
        result = run(service(fake.url).list_models(None))
    assert result["status"] == "ok" and result["count"] == 2
    assert result["version"] is None
    assert result["loaded_known"] is False and result["loaded_count"] == 0
    assert len(result["warnings"]) == 2


def test_empty_server_lists_no_models():
    with FakeOllama({("GET", "/api/tags"): (200, {"models": []}), ("GET", "/api/ps"): (200, {"models": None})}) as fake:
        result = run(service(fake.url).list_models(None))
    assert result["status"] == "ok"
    assert result["count"] == 0 and result["models"] == [] and result["total_size"] == 0


def test_summarize_ignores_wrong_types():
    result = summarize_models(
        [{"name": "a:1", "size": "big", "details": "x", "capabilities": "tools", "digest": 5}],
        [None, {"name": 3}],
        None,
        {},
    )
    model = result["models"][0]
    assert model["size"] is None and model["family"] is None and model["capabilities"] == []
    assert model["loaded"] is False


def test_show_reads_details_and_truncates_long_text():
    with FakeOllama() as fake:
        result = run(service(fake.url).show_model(None, "qwen3:8b"))
    assert fake.requests[-1] == ("POST", "/api/show", {"model": "qwen3:8b"})
    assert result["status"] == "ok"
    assert result["name"] == "qwen3:8b"
    assert result["architecture"] == "qwen3"
    assert result["context_length"] == 40960
    assert result["embedding_length"] == 4096
    assert result["parameter_count"] == 8190735360
    assert result["capabilities"] == ["completion", "tools", "thinking"]
    assert result["base_models"] == ["Qwen/Qwen3 8B Base"]
    texts = result["texts"]
    assert texts["license"]["truncated"] is True and texts["license"]["length"] == 5000
    assert len(texts["license"]["text"]) == ollama_models.TEXT_LIMIT
    assert texts["parameters"]["text"].startswith("stop") and texts["parameters"]["truncated"] is False
    assert texts["system"]["text"] == "You are <b>helpful</b>."  # escaped by the page, not here


def test_show_of_a_missing_model_is_ollamas_error():
    with FakeOllama({("POST", "/api/show"): (404, {"error": "model 'x' not found"})}) as fake:
        result = run(service(fake.url).show_model(None, "x"))
    assert result["status"] == "error" and result["http_status"] == 404
    assert "not found" in result["message"]


def test_addresses_are_validated_like_the_other_ollama_endpoints():
    manager = service("http://127.0.0.1:1")
    for bad in ("ftp://ollama:11434", "ollama:11434", "http://", "http://host:99999", "http://a b:11434"):
        with pytest.raises(ValueError):
            run(manager.list_models(bad))
    assert OllamaTarget("http://Ollama:11434/").address == "http://ollama:11434"
    assert OllamaTarget("https://example.com/ollama/").prefix == "/ollama"
    assert OllamaTarget("http://[::1]:11434").host_header == "[::1]:11434"
    # Without an address of its own the call goes to the server default.
    result = run(manager.list_models("  "))
    assert result["base_url"] == "http://127.0.0.1:1" and result["reason"] == "refused"


# --- delete ---------------------------------------------------------------------


def test_delete_sends_the_exact_listed_name():
    with FakeOllama() as fake:
        status, body = run(service(fake.url).delete_model(None, "user/abliterated:latest"))
    assert status == 200
    assert body["status"] == "ok" and body["name"] == "user/abliterated:latest" and body["size"] == 2_000_000_000
    assert fake.requests[-1] == (
        "DELETE", "/api/delete", {"model": "user/abliterated:latest", "name": "user/abliterated:latest"}
    )


@pytest.mark.parametrize("name", ["user/abliterated", "USER/abliterated:latest", "qwen3:8b ", "missing:latest"])
def test_delete_refuses_names_not_exactly_in_a_fresh_list(name):
    with FakeOllama() as fake:
        status, body = run(service(fake.url).delete_model(None, name))
    assert status == 404 and body["status"] == "not_found"
    assert fake.paths("DELETE") == []
    assert fake.paths("GET") == ["/api/tags"]


@pytest.mark.parametrize("name", ["", "   ", "bad\nname", "x" * 501])
def test_delete_rejects_malformed_names(name):
    with pytest.raises(ValueError):
        run(service("http://127.0.0.1:1").delete_model(None, name))


def test_delete_refuses_a_model_a_task_is_using_without_asking_ollama():
    with FakeOllama() as fake:
        manager = service(fake.url, in_use=lambda: {"qwen3:8b": "評測任務正在使用此模型"})
        status, body = run(manager.delete_model(None, "qwen3:8b"))
        assert status == 409 and body["status"] == "in_use" and "評測" in body["detail"]
        # Ollama's implied registry, namespace and ":latest" name the same model.
        manager = service(fake.url, in_use=lambda: {"registry.ollama.ai/library/qwen3:8b": "x"})
        assert run(manager.delete_model(None, "qwen3:8b"))[0] == 409
        manager = service(fake.url, in_use=lambda: {"User/Abliterated": "LoRA"})
        assert run(manager.delete_model(None, "user/abliterated:latest"))[0] == 409
        assert fake.requests == []
        manager = service(fake.url, in_use=lambda: {"qwen3:4b": "another model"})
        assert run(manager.delete_model(None, "user/abliterated:latest"))[0] == 200
    assert fake.paths("DELETE") == ["/api/delete"]


def test_delete_checks_tasks_again_before_deleting():
    state = {"calls": 0}

    def in_use():
        state["calls"] += 1
        return {} if state["calls"] == 1 else {"qwen3:8b": "Ollama 匯入任務正在建立此模型"}

    with FakeOllama() as fake:
        status, body = run(service(fake.url, in_use=in_use).delete_model(None, "qwen3:8b"))
    assert status == 409
    assert fake.paths("DELETE") == []


def test_delete_reports_ollamas_refusal_and_unknown_outcome():
    with FakeOllama({("DELETE", "/api/delete"): (500, {"error": "permission denied"})}) as fake:
        status, body = run(service(fake.url).delete_model(None, "qwen3:8b"))
    assert status == 502 and body["status"] == "error" and "permission denied" in body["detail"]

    def stall(handler):
        time.sleep(DEADLINE + 1)
        return 200, None

    with FakeOllama({("DELETE", "/api/delete"): stall}) as fake:
        (status, body), elapsed = timed(service(fake.url).delete_model(None, "qwen3:8b"))
    assert status == 504 and body["status"] == "unknown"
    assert elapsed < DEADLINE + MARGIN


def test_canonical_names():
    assert canonical_model_name("Qwen3") == "qwen3:latest"
    assert canonical_model_name("library/qwen3:8b") == "qwen3:8b"
    assert canonical_model_name("registry.ollama.ai/library/qwen3") == "qwen3:latest"
    assert canonical_model_name("library/user/model") == "library/user/model:latest"
    assert canonical_model_name("hf.co/user/repo:Q4_K_M") == "hf.co/user/repo:q4_k_m"
    assert canonical_model_name("localhost:5000/user/model") == "localhost:5000/user/model:latest"


# --- the WebUI's side -----------------------------------------------------------


def test_tasks_that_use_ollama_models_are_found(monkeypatch):
    import app.main as main_module
    from app.eval_manager import EvalRun
    from app.lora_manager import LoRATask
    from app.ollama_import import OllamaImport

    monkeypatch.setattr(main_module.ollama_manager, "current", OllamaImport(
        id="i", status="running", output_name="out", model_name="new-model:q4", base_url="http://o:11434",
        quantize=None, created_at="now",
    ))
    monkeypatch.setattr(main_module.lora_manager, "current", LoRATask(
        id="l", operation="import", status="queued", created_at="now", lora_name="lora",
        model_name="tuned:latest", base_model="base:8b",
    ))
    monkeypatch.setattr(main_module.eval_manager, "runs", {
        "e": EvalRun(id="e", status="running", created_at="now", model_source="m", model_path="evaluated:latest",
                     tasks=["gsm8k"], backend="ollama", base_url="http://o:11434"),
        "f": EvalRun(id="f", status="completed", created_at="now", model_source="m", model_path="old:latest",
                     tasks=["gsm8k"], backend="ollama", base_url="http://o:11434"),
    })
    names = main_module.ollama_models_in_use()
    assert set(names) == {"new-model:q4", "tuned:latest", "base:8b", "evaluated:latest"}

    monkeypatch.setattr(main_module.ollama_manager, "current", None)
    monkeypatch.setattr(main_module.lora_manager, "current", LoRATask(
        id="m", operation="merge", status="running", created_at="now", lora_name="lora", base_model="out",
    ))
    monkeypatch.setattr(main_module.eval_manager, "runs", {})
    assert main_module.ollama_models_in_use() == {}


def test_endpoints(monkeypatch):
    import app.main as main_module
    from fastapi.testclient import TestClient

    with FakeOllama() as fake:
        monkeypatch.setattr(main_module, "ollama_model_service", OllamaModelService(
            fake.url, timeouts=FAST, in_use=lambda: {"qwen3:8b": "評測任務正在使用此模型"},
        ))
        client = TestClient(main_module.app)
        listed = client.get("/api/ollama/manager/models").json()
        assert listed["status"] == "ok" and listed["count"] == 2 and listed["base_url"] == fake.url
        assert client.get("/api/ollama/manager/models", params={"base_url": "ollama:11434"}).status_code == 400
        shown = client.get("/api/ollama/manager/model", params={"name": "qwen3:8b"}).json()
        assert shown["context_length"] == 40960
        assert client.delete("/api/ollama/manager/model", params={"name": "qwen3:8b"}).status_code == 409
        missing = client.delete("/api/ollama/manager/model", params={"name": "nope"})
        assert missing.status_code == 404 and missing.json()["detail"]
        deleted = client.delete("/api/ollama/manager/model", params={"name": "user/abliterated:latest"})
        assert deleted.status_code == 200 and deleted.json()["name"] == "user/abliterated:latest"
        refused = client.delete(
            "/api/ollama/manager/model",
            params={"name": "user/abliterated:latest", "base_url": f"http://127.0.0.1:{unused_port()}"},
        )
        assert refused.status_code == 503 and refused.json()["status"] == "unreachable"
        # No nvidia-smi from a test.
        monkeypatch.setattr(main_module.subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(OSError()))
        assert client.get("/api/system").json()["ollama_manager_timeouts"] == FAST
    assert fake.paths("DELETE") == ["/api/delete"]


def test_the_panel_script_is_wired_into_the_page():
    from pathlib import Path
    import re

    static = Path(__file__).resolve().parent.parent / "app" / "static"
    page = (static / "index.html").read_text(encoding="utf-8")
    scripts = [name for name in re.findall(r'<script src="/static/([\w.-]+)\?v=', page)]
    assert scripts.index("ollama-models.js") < scripts.index("app.js")
    application = (static / "app.js").read_text(encoding="utf-8")
    panel = (static / "ollama-models.js").read_text(encoding="utf-8")
    for hook in ("ollamaModels.init();", "ollamaModels.refresh();", "ollamaModels.render();",
                 "ollamaModels.noteImport(item);", "ollamaModels.configure(system);"):
        assert hook in application
    # Every element the panel looks up exists on the page.
    for element in set(re.findall(r"el\('#(\w+)'\)", panel)) | set(re.findall(r"el\(`#(\w+)\$", panel)):
        assert f'id="{element}"' in page or element == "ollamaModelDetails", element
    # Every string it asks for exists in all four languages.
    catalog = (static / "i18n.js").read_text(encoding="utf-8")
    blocks = re.split(r"\n  '?(?:zh-TW|zh-CN|en|ja)'?: \{", catalog)[1:]
    assert len(blocks) == 4
    keys = set(re.findall(r"t\('(om\w+)'", panel)) | {f"omPhase_{p}" for p in ("resolve", "connect", "tls", "send", "receive")}
    keys |= {f"omReason_{r}" for r in ("refused", "dns", "network", "closed", "busy", "stuck", "address")}
    keys |= {f"omText_{n}" for n in ("parameters", "system", "template", "license")}
    for block in blocks:
        missing = [key for key in keys if f" {key}:'" not in block]
        assert not missing, missing
