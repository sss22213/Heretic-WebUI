"""Pushing a model from an Ollama server to ollama.com: copy and push, the
progress it reports, how it fails, its idle timeout and cancel, all against a
fake Ollama server (nothing here talks to a real one)."""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.ollama_models import OllamaModelService
from app.ollama_push import (
    OllamaPushService,
    PushRefused,
    parse_hub_name,
    timeouts_from_env,
)

DIGEST_A = "sha256:" + "a" * 64
DIGEST_B = "sha256:" + "b" * 64
LAYER_1 = "sha256:" + "1" * 64
LAYER_2 = "sha256:" + "2" * 64
SIGNIN_URL = "https://ollama.com/connect?name=host&key=c3NoLWVkMjU1MTk"
FAST = {"idle": 5.0, "check": 2.0, "copy": 2.0}
# Generous: the machine may be busy; the waits end as soon as the state is there.
PATIENCE = 10.0


def wait_until(predicate, timeout=PATIENCE, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not reached in time")


class Stream:
    """The push response, written as Ollama writes it: chunked NDJSON."""

    def __init__(self, handler, fake):
        self.handler = handler
        self.fake = fake
        self.started = False

    def _write(self, data: bytes) -> bool:
        try:
            self.handler.wfile.write(data)
            self.handler.wfile.flush()
            return True
        except OSError:
            self.fake.disconnected.set()
            return False

    def start(self):
        if not self.started:
            self.started = True
            return self._write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
        return True

    def line(self, payload) -> bool:
        if not self.start():
            return False
        data = json.dumps(payload).encode() + b"\n"
        return self._write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

    def end(self):
        self.start()
        self._write(b"0\r\n\r\n")

    def until_disconnected(self, payload, interval=0.02, limit=PATIENCE):
        """Repeat a line until the client goes away (what Ollama does while an upload waits)."""
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            if not self.line(payload):
                return
            time.sleep(interval)


def push_ok(stream, body):
    stream.line({"status": "retrieving manifest"})
    for completed in (0, 400, 1000):
        stream.line({"status": "pushing 111111111111", "digest": LAYER_1, "total": 1000, "completed": completed})
    # Already on ollama.com: comes once, complete.
    stream.line({"status": "pushing 222222222222", "digest": LAYER_2, "total": 500, "completed": 500})
    stream.line({"status": "pushing manifest"})
    stream.line({"status": "success"})
    stream.end()


class FakeOllama:
    """An Ollama stand-in with a model list that copy and delete change."""

    def __init__(self, models=None, me=None, push=push_ok):
        # name -> (digest, size)
        self.models = dict(models if models is not None else {
            "abliterated:latest": (DIGEST_A, 1500),
            "alice/ready:latest": (DIGEST_B, 1500),
        })
        self.me = me if me is not None else (200, {"name": "alice", "plan": "free"})
        self.push = push
        self.requests = []
        self.disconnected = threading.Event()
        self.lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def _reply(self, status, payload):
                data = b"" if payload is None else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                with fake.lock:
                    fake.requests.append((self.command, self.path, body))
                route = (self.command, self.path)
                if route == ("GET", "/api/tags"):
                    with fake.lock:
                        models = [{"name": name, "model": name, "digest": digest, "size": size}
                                  for name, (digest, size) in fake.models.items()]
                    return self._reply(200, {"models": models})
                if route == ("POST", "/api/me"):
                    me = fake.me() if callable(fake.me) else fake.me
                    return self._reply(*me)
                if route == ("POST", "/api/copy"):
                    with fake.lock:
                        if body["source"] not in fake.models:
                            return self._reply(404, {"error": f"model \"{body['source']}\" not found"})
                        fake.models[body["destination"]] = fake.models[body["source"]]
                    return self._reply(200, {"status": "success"})
                if route == ("DELETE", "/api/delete"):
                    with fake.lock:
                        if fake.models.pop(body["model"], None) is None:
                            return self._reply(404, {"error": "not found"})
                    return self._reply(200, None)
                if route == ("POST", "/api/push"):
                    stream = Stream(self, fake)
                    fake.push(stream, body)
                    self.close_connection = True
                    return None
                return self._reply(404, {"error": "not found"})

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

    def calls(self, method=None, path=None):
        with self.lock:
            return [(m, p, b) for m, p, b in self.requests if method in (None, m) and path in (None, p)]

    def paths(self):
        with self.lock:
            return [f"{method} {path}" for method, path, _ in self.requests]


class Store:
    def __init__(self, value=None):
        self.value = value

    def load(self):
        return self.value

    def save(self, value):
        self.value = value


def service(url, timeouts=None, in_use=None, store=None, **kwargs):
    store = store or Store()
    return OllamaPushService(
        url, timeouts={**FAST, **(timeouts or {})}, in_use=in_use,
        load_namespace=store.load, save_namespace=store.save, poll_interval=0.05, **kwargs,
    )


def finished(push):
    return wait_until(lambda: (task := push.snapshot()) and not task["active"] and task)


def run(coroutine):
    return asyncio.run(coroutine)


# --- names ----------------------------------------------------------------------


@pytest.mark.parametrize("value,full,short", [
    ("alice/model", "alice/model:latest", "alice/model"),
    (" alice/model:q4_K_M ", "alice/model:q4_K_M", "alice/model:q4_K_M"),
    ("your-name/m.v2:1.0", "your-name/m.v2:1.0", "your-name/m.v2:1.0"),
    ("_x/Model_3:latest", "_x/Model_3:latest", "_x/Model_3"),
])
def test_hub_names_follow_ollamas_rules(value, full, short):
    name = parse_hub_name(value)
    assert name.full == full and name.short == short
    assert name.hub_url == f"https://ollama.com/{short}"
    assert name.pull_command == f"ollama pull {short}"


@pytest.mark.parametrize("value,needle", [
    ("", "目標名稱"),
    ("model", "namespace/模型名"),
    ("model:tag", "namespace/模型名"),
    ("registry.ollama.ai/alice/model", "registry"),
    ("a/b/c", "registry"),
    ("a/b/c/d", "三段"),
    ("alice//model", "空白的段"),
    ("alice/model:", "空白的段"),
    ("/model", "空白的段"),
    ("al.ice/model", "namespace"),
    ("-alice/model", "namespace"),
    ("library/model", "library"),
    ("alice/-model", "模型名"),
    ("alice/model:-t", "tag"),
    ("alice/mo:del:tag", "tag"),
    ("alice/mo del", "空白"),
    ("alice/mo\x01del", "目標名稱"),
    ("a" * 81 + "/model", "80"),
    ("alice/" + "m" * 81, "80"),
    ("alice/model:" + "t" * 81, "80"),
])
def test_bad_hub_names_are_refused_with_a_reason(value, needle):
    with pytest.raises(ValueError) as error:
        parse_hub_name(value)
    assert needle in str(error.value), str(error.value)


def test_start_validates_before_anything_runs():
    push = service("http://127.0.0.1:1")
    for source, target in (("", "alice/m"), ("bad\nname", "alice/m"), ("x" * 501, "alice/m"), ("m", "m")):
        with pytest.raises(ValueError):
            push.start(source, target)
    with pytest.raises(ValueError):
        push.start("m", "alice/m", base_url="ollama:11434")
    assert push.snapshot() is None


def test_timeouts_default_and_follow_the_environment():
    assert timeouts_from_env({}) == {"idle": 600.0, "check": 15.0, "copy": 30.0}
    assert timeouts_from_env({
        "OLLAMA_PUSH_IDLE_TIMEOUT": "3600", "OLLAMA_PUSH_CHECK_TIMEOUT": "x", "OLLAMA_PUSH_COPY_TIMEOUT": "-1",
    }) == {"idle": 3600.0, "check": 15.0, "copy": 30.0}
    clamped = timeouts_from_env({"OLLAMA_PUSH_IDLE_TIMEOUT": "1", "OLLAMA_PUSH_COPY_TIMEOUT": "1e9"})
    assert clamped["idle"] == 10.0 and clamped["copy"] == 600.0


# --- copy and push ----------------------------------------------------------------


def test_copy_then_push_and_remove_the_copy():
    store = Store()
    with FakeOllama() as fake:
        push = service(fake.url, store=store)
        started = push.start("abliterated:latest", "alice/abliterated:q4")
        assert started["status"] == "preparing" and started["active"] is True
        assert store.value == "alice" and push.status()["namespace"] == "alice"
        task = finished(push)
        assert task["status"] == "completed", task
        assert fake.paths() == ["GET /api/tags", "POST /api/me", "POST /api/copy", "POST /api/push"]
        assert fake.calls("POST", "/api/copy")[0][2] == {
            "source": "abliterated:latest", "destination": "alice/abliterated:q4",
        }
        assert fake.calls("POST", "/api/push")[0][2] == {"model": "alice/abliterated:q4", "stream": True}
        assert task["copy_needed"] and task["copied"] and not task["replaced_existing"]
        assert task["signed_in_as"] == "alice"
        assert task["hub_url"] == "https://ollama.com/alice/abliterated:q4"
        assert task["pull_command"] == "ollama pull alice/abliterated:q4"
        assert (task["bytes_completed"], task["bytes_total"], task["percent"]) == (1500, 1500, 100.0)
        assert (task["layers_seen"], task["layers_done"]) == (2, 2)
        assert task["status_line"] == "success"
        assert task["error"] is None and task["error_kind"] is None
        log = "\n".join(task["log"])
        assert "已在 ollama.com 上，略過" in log and "上傳完成" in log and "推送完成" in log
        assert task["copy_removable"] is True
        assert "alice/abliterated:q4" in fake.models

        status, body = run(push.remove_copy())
        assert status == 200 and body["removed"] == "alice/abliterated:q4"
        assert body["task"]["copy_removed"] is True and body["task"]["copy_removable"] is False
        assert fake.calls("DELETE", "/api/delete")[0][2] == {
            "model": "alice/abliterated:q4", "name": "alice/abliterated:q4",
        }
        assert "alice/abliterated:q4" not in fake.models and "abliterated:latest" in fake.models
        again, body = run(push.remove_copy())
        assert again == 409 and body["status"] == "not_offered"


def test_a_model_already_named_for_the_hub_is_pushed_without_a_copy():
    with FakeOllama() as fake:
        push = service(fake.url)
        push.start("alice/ready:latest", "alice/ready")
        task = finished(push)
    assert task["status"] == "completed", task
    assert fake.paths() == ["GET /api/tags", "POST /api/me", "POST /api/push"]
    assert fake.calls("POST", "/api/push")[0][2]["model"] == "alice/ready:latest"
    assert task["copy_needed"] is False and task["copied"] is False and task["copy_removable"] is False
    assert task["hub_url"] == "https://ollama.com/alice/ready"
    assert run(push.remove_copy())[0] == 409


def test_a_target_that_holds_another_model_is_not_overwritten_unless_asked():
    models = {"abliterated:latest": (DIGEST_A, 1500), "alice/abliterated:latest": (DIGEST_B, 900)}
    with FakeOllama(models=models) as fake:
        push = service(fake.url)
        push.start("abliterated:latest", "alice/abliterated")
        task = finished(push)
        assert task["status"] == "failed" and task["error_kind"] == "target_exists", task
        assert "alice/abliterated:latest" in task["error"]
        assert fake.calls("POST", "/api/copy") == [] and fake.calls("POST", "/api/push") == []
        assert task["replace_existing"] is False

        push.start("abliterated:latest", "alice/abliterated", replace_existing=True)
        task = finished(push)
        assert task["status"] == "completed", task
        assert task["copied"] and task["replaced_existing"] and task["replace_existing"]
        assert fake.models["alice/abliterated:latest"] == (DIGEST_A, 1500)


def test_a_target_that_already_is_the_same_model_is_not_copied_again():
    models = {"abliterated:latest": (DIGEST_A, 1500), "Alice/Abliterated:latest": (DIGEST_A, 1500)}
    with FakeOllama(models=models) as fake:
        push = service(fake.url)
        push.start("abliterated:latest", "alice/abliterated")
        task = finished(push)
    assert task["status"] == "completed", task
    assert fake.calls("POST", "/api/copy") == []
    # The name the server lists, which is the one it has a manifest for.
    assert fake.calls("POST", "/api/push")[0][2]["model"] == "Alice/Abliterated:latest"
    assert task["copied"] is False and task["copy_removable"] is False


def test_a_source_not_listed_exactly_is_not_pushed():
    with FakeOllama() as fake:
        push = service(fake.url)
        push.start("Abliterated", "alice/abliterated")
        task = finished(push)
    assert task["error_kind"] == "not_found" and "Abliterated" in task["error"]
    assert fake.paths() == ["GET /api/tags"]


# --- progress ---------------------------------------------------------------------


def test_progress_is_summed_over_layers_while_it_streams():
    gates = [threading.Event() for _ in range(3)]

    def staged(stream, body):
        stream.line({"status": "retrieving manifest"})
        stream.line({"status": "pushing 111111111111", "digest": LAYER_1, "total": 1000, "completed": 300})
        gates[0].wait(PATIENCE)
        stream.line({"status": "pushing 111111111111", "digest": LAYER_1, "total": 1000, "completed": 1000})
        stream.line({"status": "pushing 222222222222", "digest": LAYER_2, "total": 600, "completed": 100})
        gates[1].wait(PATIENCE)
        stream.line({"status": "pushing 222222222222", "digest": LAYER_2, "total": 600, "completed": 600})
        stream.line({"status": "pushing manifest"})
        gates[2].wait(PATIENCE)
        stream.line({"status": "success"})
        stream.end()

    with FakeOllama(push=staged) as fake:
        push = service(fake.url)
        try:
            push.start("abliterated:latest", "alice/abliterated")
            # The second layer is not announced yet: the model's size is the floor.
            task = wait_until(lambda: (t := push.snapshot())["bytes_completed"] == 300 and t)
            assert task["status"] == "pushing" and task["bytes_total"] == 1500 and task["percent"] == 20.0
            assert task["status_line"] == "pushing 111111111111"
            assert (task["layers_seen"], task["layers_done"]) == (1, 0)
            gates[0].set()
            task = wait_until(lambda: (t := push.snapshot())["bytes_completed"] == 1100 and t)
            # Both layers known: 1600 is more than the listed size.
            assert task["bytes_total"] == 1600 and task["percent"] == 68.8
            assert (task["layers_seen"], task["layers_done"]) == (2, 1)
            gates[1].set()
            task = wait_until(lambda: (t := push.snapshot())["status_line"] == "pushing manifest" and t)
            assert task["bytes_completed"] == task["bytes_total"] == 1600 and task["active"]
            gates[2].set()
            task = finished(push)
        finally:
            for gate in gates:
                gate.set()
    assert task["status"] == "completed" and task["percent"] == 100.0
    assert any("進度" in line for line in task["log"])


def test_the_combined_progress_of_tensor_layers_is_read_too():
    def tensors(stream, body):
        stream.line({"status": "retrieving manifest"})
        for completed in (0, 5000, 9000):
            stream.line({"status": "pushing model", "digest": "sha256:model", "total": 9000, "completed": completed})
        stream.line({"status": "success"})
        stream.end()

    with FakeOllama(push=tensors) as fake:
        push = service(fake.url)
        push.start("alice/ready:latest", "alice/ready")
        task = finished(push)
    assert task["status"] == "completed"
    assert (task["bytes_completed"], task["bytes_total"], task["layers_seen"]) == (9000, 9000, 1)


# --- authorisation and errors -----------------------------------------------------


def test_a_server_that_is_not_signed_in_stops_before_anything_changes():
    me = (401, {"error": "unauthorized", "signin_url": SIGNIN_URL})
    with FakeOllama(me=me) as fake:
        push = service(fake.url)
        push.start("abliterated:latest", "alice/abliterated")
        task = finished(push)
    assert task["status"] == "failed" and task["error_kind"] == "not_signed_in", task
    assert fake.paths() == ["GET /api/tags", "POST /api/me"]
    assert task["signin_url"] == SIGNIN_URL and SIGNIN_URL in task["error"]
    for step in ("ollama signin", "docker exec -it", "https://ollama.com/settings/keys", "id_ed25519.pub"):
        assert step in task["error"], step
    assert task["raw_error"] == "unauthorized" and "unauthorized" in task["error"]
    assert task["copy_removable"] is False


def test_a_signin_url_that_is_not_ollama_com_is_not_passed_on():
    me = (401, {"error": "unauthorized", "signin_url": "https://evil.example/connect"})
    with FakeOllama(me=me) as fake:
        push = service(fake.url)
        push.start("abliterated:latest", "alice/abliterated")
        task = finished(push)
    assert task["error_kind"] == "not_signed_in" and task["signin_url"] is None
    assert "evil.example" not in task["error"]


@pytest.mark.parametrize("raw", [
    "unauthorized: access denied",
    "401: {\"errors\":[{\"code\":\"UNAUTHORIZED\"}]}",
    "max retries exceeded: http status 401 Unauthorized: {}",
])
def test_a_refused_push_is_explained_by_asking_who_the_server_is(raw):
    answers = iter([(200, {"name": "alice"}), (401, {"error": "unauthorized", "signin_url": SIGNIN_URL})])

    def refused(stream, body):
        stream.line({"status": "retrieving manifest"})
        stream.line({"error": raw})
        stream.end()

    with FakeOllama(me=lambda: next(answers), push=refused) as fake:
        push = service(fake.url)
        push.start("abliterated:latest", "alice/abliterated")
        task = finished(push)
    assert task["status"] == "failed" and task["error_kind"] == "not_signed_in", task
    assert task["raw_error"] == raw and raw in task["error"]
    assert task["signin_url"] == SIGNIN_URL
    assert fake.paths().count("POST /api/me") == 2
    # The copy was made before the hub refused: it may be removed.
    assert task["copied"] and task["copy_removable"]


def test_a_namespace_that_is_not_the_signed_in_account():
    with FakeOllama(me=(200, {"name": "bob"})) as fake:
        push = service(fake.url)
        push.start("abliterated:latest", "alice/abliterated")
        task = finished(push)
        assert task["error_kind"] == "namespace_mismatch", task
        assert "bob" in task["error"] and "alice" in task["error"] and task["signed_in_as"] == "bob"
        assert fake.calls("POST", "/api/copy") == []

        def refused(stream, body):
            stream.line({"status": "retrieving manifest"})
            stream.line({"error": "unauthorized: access denied"})
            stream.end()

        fake.push = refused
        push.start("abliterated:latest", "alice/abliterated", ignore_namespace_mismatch=True)
        task = finished(push)
    assert task["ignore_namespace_mismatch"] is True
    assert any("bob" in warning for warning in task["warnings"])
    assert task["error_kind"] == "namespace_mismatch" and task["raw_error"] == "unauthorized: access denied"


def test_a_sign_in_state_that_cannot_be_checked_does_not_stop_the_push():
    with FakeOllama(me=(503, {"error": "account unavailable"})) as fake:
        push = service(fake.url)
        push.start("alice/ready:latest", "alice/ready")
        task = finished(push)
    assert task["status"] == "completed", task
    assert task["signed_in_as"] is None
    assert any("account unavailable" in warning for warning in task["warnings"])


@pytest.mark.parametrize("raw,kind", [
    ("max retries exceeded: Post \"https://registry.ollama.ai/v2/alice/m/blobs/uploads/\": "
     "dial tcp: lookup registry.ollama.ai: no such host", "hub_unreachable"),
    ("http status 502 Bad Gateway: upstream", "hub_unreachable"),
    ("open /root/.ollama/models/manifests/x: no such file or directory", "not_found"),
    ("invalid model name", "invalid_name"),
    ("something odd happened", "ollama_error"),
])
def test_an_error_in_the_stream_ends_the_push_with_its_kind(raw, kind):
    def failing(stream, body):
        stream.line({"status": "retrieving manifest"})
        stream.line({"status": "pushing 111111111111", "digest": LAYER_1, "total": 1000, "completed": 10})
        stream.line({"error": raw})
        stream.end()

    with FakeOllama(push=failing) as fake:
        push = service(fake.url)
        push.start("alice/ready:latest", "alice/ready")
        task = finished(push)
    assert task["status"] == "failed" and task["error_kind"] == kind, task
    assert task["raw_error"] == raw and raw in task["error"]
    assert task["hub_url"] is None


def test_an_error_before_the_stream_is_read_from_the_plain_reply():
    def plain(stream, body):
        stream.handler._reply(500, {"error": "model is required"})

    with FakeOllama(push=plain) as fake:
        push = service(fake.url)
        push.start("alice/ready:latest", "alice/ready")
        task = finished(push)
    assert task["error_kind"] == "ollama_error" and "HTTP 500" in task["error"]
    assert task["raw_error"] == "model is required"


def test_a_stream_that_ends_without_success_is_a_disconnect():
    def cut(stream, body):
        stream.line({"status": "retrieving manifest"})
        stream.line({"status": "pushing 111111111111", "digest": LAYER_1, "total": 1000, "completed": 10})
        stream.end()

    with FakeOllama(push=cut) as fake:
        push = service(fake.url)
        push.start("alice/ready:latest", "alice/ready")
        task = finished(push)
    assert task["status"] == "failed" and task["error_kind"] == "disconnected"


def test_an_unreachable_server_fails_the_task_quickly():
    push = service("http://127.0.0.1:1")
    push.start("abliterated:latest", "alice/abliterated")
    task = finished(push)
    assert task["status"] == "failed" and task["error_kind"] == "ollama_unreachable"
    assert task["error"].startswith("找不到 Ollama")


def test_a_failed_copy_says_why():
    models = {"abliterated:latest": (DIGEST_A, 1500)}
    with FakeOllama(models=models) as fake:
        push = service(fake.url)

        def vanish(_stream, _body):
            raise AssertionError("never pushed")

        fake.push = vanish
        # Listed when checked, gone when copied.
        original = fake.models.copy()

        def me():
            fake.models.clear()
            return 200, {"name": "alice"}

        fake.me = me
        push.start("abliterated:latest", "alice/abliterated")
        task = finished(push)
        fake.models.update(original)
    assert task["error_kind"] == "not_found" and task["copied"] is False
    assert fake.calls("POST", "/api/push") == []


# --- idle timeout and cancel ----------------------------------------------------------


def test_a_server_that_goes_silent_hits_the_idle_timeout():
    release = threading.Event()

    def silent(stream, body):
        stream.line({"status": "retrieving manifest"})
        release.wait(PATIENCE)

    with FakeOllama(push=silent) as fake:
        push = service(fake.url, timeouts={"idle": 0.5})
        try:
            push.start("alice/ready:latest", "alice/ready")
            wait_until(lambda: push.snapshot()["status"] == "pushing")
            began = time.monotonic()
            task = finished(push)
            elapsed = time.monotonic() - began
        finally:
            release.set()
    assert task["status"] == "failed" and task["error_kind"] == "idle_timeout", task
    assert "0.5 秒" in task["error"] and "retrieving manifest" in task["error"]
    assert 0.4 <= elapsed < 5.0, elapsed


def test_repeating_the_same_progress_is_not_progress():
    def stuck(stream, body):
        stream.line({"status": "retrieving manifest"})
        stream.until_disconnected(
            {"status": "pushing 111111111111", "digest": LAYER_1, "total": 1000, "completed": 10}
        )

    with FakeOllama(push=stuck) as fake:
        push = service(fake.url, timeouts={"idle": 0.6})
        push.start("alice/ready:latest", "alice/ready")
        task = finished(push)
        assert task["error_kind"] == "idle_timeout", task
        # Closing the connection is what stops the push on the server.
        assert fake.disconnected.wait(PATIENCE)


def test_moving_progress_keeps_a_push_alive_past_the_idle_timeout():
    def slow(stream, body):
        stream.line({"status": "retrieving manifest"})
        for step in range(1, 13):
            stream.line({"status": "pushing 111111111111", "digest": LAYER_1, "total": 1200, "completed": step * 100})
            time.sleep(0.1)
        stream.line({"status": "success"})
        stream.end()

    with FakeOllama(push=slow) as fake:
        push = service(fake.url, timeouts={"idle": 0.6})
        push.start("alice/ready:latest", "alice/ready")
        task = finished(push)
    assert task["status"] == "completed", task


def test_cancel_closes_the_push_connection():
    def endless(stream, body):
        stream.line({"status": "retrieving manifest"})
        completed = 0
        while stream.line({"status": "pushing 111111111111", "digest": LAYER_1, "total": 10**9,
                           "completed": completed}):
            completed += 1000
            time.sleep(0.02)

    with FakeOllama(push=endless) as fake:
        push = service(fake.url)
        push.start("abliterated:latest", "alice/abliterated")
        wait_until(lambda: push.snapshot()["bytes_completed"] > 0)
        cancelling = push.cancel()
        assert cancelling["status"] in ("cancelling", "cancelled")
        task = finished(push)
        assert task["status"] == "cancelled" and task["error"] is None
        assert fake.disconnected.wait(PATIENCE)
    assert any("關閉與 Ollama 的推送連線" in line for line in task["log"])
    assert task["copy_removable"] is True
    with pytest.raises(PushRefused) as refused:
        push.cancel()
    assert refused.value.status_code == 409 and refused.value.status == "not_active"


def test_cancel_before_the_push_starts_sends_no_push():
    release = threading.Event()

    def slow_me():
        release.wait(PATIENCE)
        return 200, {"name": "alice"}

    with FakeOllama(me=slow_me) as fake:
        push = service(fake.url)
        try:
            push.start("abliterated:latest", "alice/abliterated")
            wait_until(lambda: fake.calls("POST", "/api/me"))
            push.cancel()
            task = finished(push)
        finally:
            release.set()
    assert task["status"] == "cancelled"
    assert fake.calls("POST", "/api/copy") == [] and fake.calls("POST", "/api/push") == []


# --- one at a time and the delete guard ---------------------------------------------


def test_one_push_at_a_time_and_its_models_count_as_in_use():
    release = threading.Event()

    def held(stream, body):
        stream.line({"status": "retrieving manifest"})
        stream.line({"status": "pushing 111111111111", "digest": LAYER_1, "total": 1000, "completed": 1})
        release.wait(PATIENCE)
        stream.line({"status": "success"})
        stream.end()

    with FakeOllama(push=held) as fake:
        push = service(fake.url)
        try:
            push.start("abliterated:latest", "alice/abliterated")
            wait_until(lambda: push.snapshot()["status"] == "pushing")
            with pytest.raises(PushRefused) as refused:
                push.start("alice/ready:latest", "alice/ready")
            assert refused.value.status_code == 409 and refused.value.status == "busy"

            names = push.in_use()
            assert set(names) == {"abliterated:latest", "alice/abliterated:latest"}
            assert all("正在推送到 ollama.com" in reason for reason in names.values())
            manager = OllamaModelService(fake.url, timeouts={"list": 2.0, "show": 2.0, "delete": 2.0},
                                         in_use=push.in_use)
            for name in ("abliterated:latest", "alice/abliterated:latest", "Alice/Abliterated"):
                status, body = run(manager.delete_model(None, name))
                assert status == 409 and body["status"] == "in_use", (name, body)
            assert fake.calls("DELETE", "/api/delete") == []
        finally:
            release.set()
        task = finished(push)
    assert task["status"] == "completed"
    assert push.in_use() == {}


def test_a_model_another_task_uses_is_not_pushed():
    with FakeOllama() as fake:
        push = service(fake.url, in_use=lambda: {"abliterated": "評測任務正在使用此模型"})
        with pytest.raises(PushRefused) as refused:
            push.start("abliterated:latest", "alice/abliterated")
        assert refused.value.status == "in_use" and "評測" in refused.value.message
        push = service(fake.url, in_use=lambda: {"alice/abliterated:latest": "Ollama 匯入任務正在建立此模型"})
        with pytest.raises(PushRefused):
            push.start("abliterated:latest", "alice/abliterated")
    assert fake.requests == []


def test_the_recheck_ignores_the_push_itself_but_not_a_task_started_meanwhile():
    calls = {"count": 0}
    holder = {}

    def in_use():
        # Like main.py's ollama_models_in_use: the push's own names are listed too.
        calls["count"] += 1
        names = {}
        if calls["count"] > 1 and holder.get("claim"):
            names["abliterated:latest"] = "評測任務正在使用此模型"
        for name, reason in holder["push"].in_use().items():
            names.setdefault(name, reason)
        return names

    with FakeOllama() as fake:
        holder["push"] = push = service(fake.url, in_use=in_use)
        push.start("abliterated:latest", "alice/abliterated")
        assert finished(push)["status"] == "completed"
        holder["claim"] = True
        calls["count"] = 0
        push.start("abliterated:latest", "alice/abliterated")
        task = finished(push)
    assert task["error_kind"] == "in_use" and "評測" in task["error"]
    assert len(fake.calls("POST", "/api/copy")) == 1 and len(fake.calls("POST", "/api/push")) == 1


def test_the_copy_is_not_removed_when_the_source_is_gone():
    with FakeOllama() as fake:
        push = service(fake.url)
        push.start("abliterated:latest", "alice/abliterated")
        assert finished(push)["status"] == "completed"
        del fake.models["abliterated:latest"]
        status, body = run(push.remove_copy())
        assert status == 409 and body["status"] == "source_missing"
        assert fake.calls("DELETE", "/api/delete") == []
        # Back, but holding another model: still not the same one.
        fake.models["abliterated:latest"] = (DIGEST_B, 1)
        assert run(push.remove_copy())[1]["status"] == "source_missing"
        assert body["task"]["copy_removable"] is True
        # Someone deleted the copy by hand.
        fake.models["abliterated:latest"] = (DIGEST_A, 1500)
        del fake.models["alice/abliterated:latest"]
        status, body = run(push.remove_copy())
    assert status == 404 and body["task"]["copy_removable"] is False


def test_remove_copy_refuses_while_the_push_runs():
    release = threading.Event()

    def held(stream, body):
        stream.line({"status": "retrieving manifest"})
        release.wait(PATIENCE)
        stream.end()

    with FakeOllama(push=held) as fake:
        push = service(fake.url)
        try:
            push.start("abliterated:latest", "alice/abliterated")
            wait_until(lambda: push.snapshot()["status"] == "pushing")
            assert run(push.remove_copy())[1]["status"] == "not_offered"
        finally:
            release.set()
        finished(push)


# --- account -------------------------------------------------------------------------


def test_the_account_check_reports_the_sign_in_state():
    with FakeOllama() as fake:
        push = service(fake.url)
        result = run(push.account(None))
        assert result["status"] == "signed_in" and result["user"] == "alice" and result["base_url"] == fake.url
        fake.me = (401, {"error": "unauthorized", "signin_url": SIGNIN_URL})
        result = run(push.account(None))
        assert result["status"] == "not_signed_in" and result["signin_url"] == SIGNIN_URL
        assert "ollama signin" in result["detail"]
        fake.me = (404, {"error": "404 page not found"})
        assert "/api/me" in run(push.account(None))["detail"]
    result = run(service("http://127.0.0.1:1").account(None))
    assert result["status"] == "unreachable" and result["reason"] == "refused"
    with pytest.raises(ValueError):
        run(push.account("ollama:11434"))


# --- the WebUI's side -------------------------------------------------------------------


def test_the_namespace_is_kept_beside_the_ui_settings(tmp_path):
    from app.main import SettingsStore, UISettingsRequest

    store = SettingsStore(tmp_path / "settings.json")
    assert store.get_value("ollama_push_namespace") is None
    store.set_value("ollama_push_namespace", "alice")
    assert store.save(UISettingsRequest(language="ja")) == {"language": "ja"}
    assert store.get() == {"language": "ja"}
    assert SettingsStore(tmp_path / "settings.json").get_value("ollama_push_namespace") == "alice"
    store.set_value("ollama_push_namespace", "bob")
    assert store.get() == {"language": "ja"}

    # What the service makes of a stored value.
    assert service("http://127.0.0.1:1", store=Store("alice")).status()["namespace"] == "alice"
    assert service("http://127.0.0.1:1", store=Store("not a namespace")).status()["namespace"] is None
    assert service("http://127.0.0.1:1", store=Store(5)).status()["namespace"] is None


def test_endpoints(monkeypatch, tmp_path):
    import app.main as main_module
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main_module, "settings_store", main_module.SettingsStore(tmp_path / "settings.json"))
    with FakeOllama() as fake:
        # The app's own service, pointed at the fake: its namespace store and
        # in-use wiring are the ones main.py set up.
        push = main_module.ollama_push_service
        monkeypatch.setattr(push, "default_base_url", fake.url)
        monkeypatch.setattr(push, "timeouts", dict(FAST))
        monkeypatch.setattr(push, "poll_interval", 0.05)
        monkeypatch.setattr(push, "_run", None)
        client = TestClient(main_module.app)

        assert client.get("/api/ollama/push").json() == {
            "task": None, "namespace": None, "idle_timeout": FAST["idle"], "default_base_url": fake.url,
        }
        bad = client.post("/api/ollama/push", json={"source": "abliterated:latest", "target": "abliterated"})
        assert bad.status_code == 400 and "namespace" in bad.json()["detail"]
        assert client.post("/api/ollama/push", json={"source": "x"}).status_code == 422
        assert client.post("/api/ollama/push", json={"source": "x", "target": "alice/x",
                                                      "base_url": "ollama:11434"}).status_code == 400
        assert client.post("/api/ollama/push/cancel").status_code == 409
        assert client.post("/api/ollama/push/remove-copy").json()["status"] == "not_offered"

        account = client.get("/api/ollama/push/account").json()
        assert account["status"] == "signed_in" and account["user"] == "alice"
        assert client.get("/api/ollama/push/account", params={"base_url": "ollama:11434"}).status_code == 400

        started = client.post("/api/ollama/push", json={"source": "abliterated:latest", "target": "alice/abliterated"})
        assert started.status_code == 202 and started.json()["task"]["target"] == "alice/abliterated:latest"
        task = wait_until(lambda: (t := client.get("/api/ollama/push").json())["task"]["active"] is False and t)
        assert task["namespace"] == "alice"
        assert main_module.settings_store.get_value("ollama_push_namespace") == "alice"
        assert task["task"]["status"] == "completed", (task["task"]["error"], task["task"]["log"])
        assert task["task"]["copy_removable"] is True
        removed = client.post("/api/ollama/push/remove-copy")
        assert removed.status_code == 200 and removed.json()["removed"] == "alice/abliterated:latest"

        # A running push: one at a time, and its models are in use for the manager.
        release = threading.Event()

        def held(stream, body):
            stream.line({"status": "retrieving manifest"})
            stream.line({"status": "pushing 111111111111", "digest": LAYER_1, "total": 1000, "completed": 1})
            release.wait(PATIENCE)
            stream.end()

        fake.push = held
        try:
            assert client.post("/api/ollama/push", json={"source": "alice/ready:latest",
                                                         "target": "alice/ready"}).status_code == 202
            wait_until(lambda: client.get("/api/ollama/push").json()["task"]["status"] == "pushing")
            busy = client.post("/api/ollama/push", json={"source": "abliterated:latest", "target": "alice/abliterated"})
            assert busy.status_code == 409 and busy.json()["status"] == "busy" and busy.json()["detail"]
            assert "alice/ready:latest" in main_module.ollama_models_in_use()
            monkeypatch.setattr(main_module, "ollama_model_service", OllamaModelService(
                fake.url, timeouts={"list": 2.0, "show": 2.0, "delete": 2.0},
                in_use=main_module.ollama_models_in_use,
            ))
            refused = client.delete("/api/ollama/manager/model", params={"name": "alice/ready:latest"})
            assert refused.status_code == 409 and "推送" in refused.json()["detail"]
            listed = client.get("/api/ollama/manager/models").json()
            assert {m["name"]: m["in_use"] for m in listed["models"]}["alice/ready:latest"]
            cancelled = client.post("/api/ollama/push/cancel")
            assert cancelled.status_code == 200
        finally:
            release.set()
        task = wait_until(lambda: (t := client.get("/api/ollama/push").json()["task"])["active"] is False and t)
        assert task["status"] == "cancelled"
        assert "alice/ready:latest" not in main_module.ollama_models_in_use()
    assert fake.calls("DELETE", "/api/delete") == [
        ("DELETE", "/api/delete", {"model": "alice/abliterated:latest", "name": "alice/abliterated:latest"})
    ]
