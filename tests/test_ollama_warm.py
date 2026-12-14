"""Loading a model into the GPU after reading its lookup table, and unloading it:
the GGUF header parser, finding a model's file, the background task (its steps,
protections, cancel) and the endpoints, against small GGUF files written here
and a fake Ollama server (nothing here talks to a real one)."""

import asyncio
import json
import os
import select
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app import ollama_warm
from app.ollama_models import OllamaModelService, modelfile_blob_digests
from app.ollama_warm import (
    BADGE_BYTES,
    GGUFError,
    HeaderCache,
    LoadRefused,
    OllamaLoadService,
    manifest_digests,
    manifest_parts,
    merged_ranges,
    models_dir_state,
    parse_keep_alive,
    parse_num_ctx,
    probe_residency,
    read_gguf_tables,
    timeouts_from_env,
)

PATIENCE = 10.0
MIB = 1 << 20
WEIGHTS = "a" * 64
OTHER = "b" * 64
PROJECTOR = "c" * 64
PLENTY = {"available": 512 << 30, "limit": None}


def wait_until(predicate, timeout=PATIENCE, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not reached in time")


def run(coroutine):
    return asyncio.run(coroutine)


# --- writing GGUF files ------------------------------------------------------------


def _string(text) -> bytes:
    data = text.encode() if isinstance(text, str) else text
    return struct.pack("<Q", len(data)) + data


def _align(value, alignment):
    return value + (-value % alignment)


def write_gguf(path, tensors, alignment=32, version=3, vocab=3000, architecture="testarch", sparse=False):
    """A GGUF with a tokenizer-like string array and the given (name, size)
    tensors; returns {name: (absolute offset, size the parser should report)}."""
    kvs = [_string("general.architecture") + struct.pack("<I", 8) + _string(architecture)]
    if alignment != 32:
        kvs.append(_string("general.alignment") + struct.pack("<II", 4, alignment))
    kvs.append(_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, vocab)
               + b"".join(_string(f"token-{index}") for index in range(vocab)))
    kvs.append(_string("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, vocab) + b"\0" * 4 * vocab)
    kvs.append(_string("general.file_type") + struct.pack("<II", 4, 15))
    kvs.append(_string("some.flag") + struct.pack("<I", 7) + b"\x01")
    kvs.append(_string("some.count") + struct.pack("<IQ", 10, 2 ** 40))
    kvs.append(_string("some.text") + struct.pack("<I", 8) + _string("x" * 5000))
    infos, offsets, offset = [], {}, 0
    for name, size in tensors:
        infos.append(_string(name) + struct.pack("<IQQ", 2, 4, max(size // 16, 1)) + struct.pack("<IQ", 0, offset))
        offsets[name] = offset
        offset = _align(offset + size, alignment)
    header = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs)) + b"".join(kvs) + b"".join(infos)
    data_offset = _align(len(header), alignment)
    end = 0
    with open(path, "wb") as handle:
        handle.write(header + b"\0" * (data_offset - len(header)))
        for index, (name, size) in enumerate(tensors):
            if not sparse:
                handle.seek(data_offset + offsets[name])
                handle.write(bytes([index % 251 + 1]) * size)
            end = max(end, data_offset + offsets[name] + size)
        handle.truncate(end)
    result = {}
    ordered = sorted(tensors, key=lambda item: offsets[item[0]])
    for index, (name, size) in enumerate(ordered):
        following = offsets[ordered[index + 1][0]] if index + 1 < len(ordered) else offsets[name] + size
        result[name] = (data_offset + offsets[name], following - offsets[name])
    return result


QWEN_LIKE = [
    ("output_norm.weight", 4096),
    ("per_layer_token_embd.weight", 3 * MIB + 100),
    ("token_embd.weight", MIB),
    ("blk.0.attn_q.weight", 2 * MIB),
]


class ModelsDir:
    """An Ollama models directory: blobs/ and manifests in either layout."""

    def __init__(self, root):
        self.root = root
        (root / "blobs").mkdir(parents=True)
        (root / "manifests").mkdir()

    @property
    def path(self):
        return str(self.root)

    def blob(self, digest, tensors=QWEN_LIKE, **kwargs):
        return write_gguf(self.root / "blobs" / f"sha256-{digest}", tensors, **kwargs)

    def manifest(self, parts, digest, projector=None, layout="manifests-v2"):
        directory = self.root.joinpath(layout, *parts[:-1])
        directory.mkdir(parents=True, exist_ok=True)
        layers = [{"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{digest}", "size": 1}]
        if projector:
            layers.append({"mediaType": "application/vnd.ollama.image.projector",
                           "digest": f"sha256:{projector}", "size": 1})
        layers.append({"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:" + "d" * 64})
        (directory / parts[-1]).write_text(json.dumps({"schemaVersion": 2, "layers": layers}))


@pytest.fixture
def models(tmp_path):
    directory = ModelsDir(tmp_path / "models")
    directory.blob(WEIGHTS)
    directory.manifest(("ollama.com", "library", "qwen4", "latest"), WEIGHTS)
    directory.manifest(("ollama.com", "library", "qwen4", "q4"), WEIGHTS)
    return directory


# --- a fake Ollama ----------------------------------------------------------------------


class FakeOllama:
    """/api/generate (load and unload), /api/show and the list's three calls."""

    def __init__(self, generate=None, modelfiles=None):
        self.generate = generate or (lambda handler, body: (200, {
            "model": body["model"], "response": "", "done": True,
            "done_reason": "unload" if body.get("keep_alive") == 0 else "load",
        }))
        self.modelfiles = modelfiles or {}
        self.requests = []
        self.disconnected = threading.Event()
        self.lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def reply(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def hold(self, release, limit=PATIENCE):
                """Wait for `release`; False when the client went away first."""
                deadline = time.monotonic() + limit
                while not release.wait(0.02):
                    readable, _, _ = select.select([self.connection], [], [], 0)
                    if readable and not self.connection.recv(1, socket.MSG_PEEK):
                        fake.disconnected.set()
                        return False
                    if time.monotonic() > deadline:
                        return False
                return True

            def handle_request(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                with fake.lock:
                    fake.requests.append((self.command, self.path, body))
                route = (self.command, self.path)
                if route == ("POST", "/api/generate"):
                    answer = fake.generate(self, body)
                    if answer is not None:
                        self.reply(*answer)
                    self.close_connection = True
                    return
                if route == ("POST", "/api/show"):
                    if body["model"] not in fake.modelfiles:
                        return self.reply(404, {"error": f"model '{body['model']}' not found"})
                    return self.reply(200, {"modelfile": fake.modelfiles[body["model"]], "details": {},
                                            "model_info": {"general.architecture": "testarch"}})
                if route == ("GET", "/api/tags"):
                    return self.reply(200, {"models": [{"name": "qwen4:latest", "model": "qwen4:latest", "size": 1},
                                                       {"name": "other:latest", "model": "other:latest", "size": 1}]})
                if route == ("GET", "/api/ps"):
                    return self.reply(200, {"models": [{"name": "qwen4:latest", "model": "qwen4:latest",
                                                        "size_vram": 123, "context_length": 8192}]})
                if route == ("GET", "/api/version"):
                    return self.reply(200, {"version": "0.0.0-test"})
                return self.reply(404, {"error": "not found"})

            do_GET = do_POST = handle_request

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
            return [body for m, p, body in self.requests if method in (None, m) and path in (None, p)]


def service(url, models_dir=None, **kwargs):
    kwargs.setdefault("timeouts", {"load": 5.0, "unload": 2.0})
    kwargs.setdefault("show_timeout", 2.0)
    kwargs.setdefault("memory", lambda: PLENTY)
    kwargs.setdefault("chunk_bytes", 256 * 1024)
    kwargs.setdefault("probe_samples", 8)
    return OllamaLoadService(url, models_dir=models_dir if models_dir is not None else "", **kwargs)


def finished(load, task_id):
    return wait_until(lambda: (task := load.snapshot(task_id)) and not task["active"] and task)


class Gate:
    """Holds every chunk of a pre-read until released, and counts readers at once."""

    def __init__(self, monkeypatch, hold=True):
        self.entered = threading.Event()
        self.release = threading.Event()
        if not hold:
            self.release.set()
        self.active = 0
        self.most = 0
        self.bytes = 0
        self.lock = threading.Lock()
        real = os.preadv

        def preadv(descriptor, buffers, offset):
            with self.lock:
                self.active += 1
                self.most = max(self.most, self.active)
            try:
                self.entered.set()
                self.release.wait(PATIENCE)
                got = real(descriptor, buffers, offset)
                with self.lock:
                    self.bytes += got
                return got
            finally:
                with self.lock:
                    self.active -= 1

        monkeypatch.setattr(ollama_warm.os, "preadv", preadv)


# --- the GGUF header --------------------------------------------------------------------


def test_the_header_gives_the_lookup_tables_and_their_byte_ranges(tmp_path):
    expected = write_gguf(tmp_path / "model.gguf", QWEN_LIKE)
    info = read_gguf_tables(tmp_path / "model.gguf")
    assert info["version"] == 3 and info["architecture"] == "testarch" and info["tensor_count"] == 4
    assert info["alignment"] == 32 and info["data_offset"] % 32 == 0
    tables = {table["name"]: (table["offset"], table["size"]) for table in info["tables"]}
    assert tables == {name: expected[name] for name in ("per_layer_token_embd.weight", "token_embd.weight")}
    # Not the last tensor: its size runs to the next one, padding included.
    assert tables["per_layer_token_embd.weight"][1] == _align(3 * MIB + 100, 32)
    assert info["table_bytes"] == sum(size for _offset, size in tables.values())
    with open(tmp_path / "model.gguf", "rb") as handle:
        handle.seek(tables["token_embd.weight"][0])
        assert handle.read(4) == bytes([3]) * 4  # the third tensor written
    assert merged_ranges(info["tables"]) == [(tables["per_layer_token_embd.weight"][0], info["table_bytes"])]


def test_the_last_tensor_runs_to_the_end_of_the_file_and_alignment_is_read(tmp_path):
    tensors = [("blk.0.ffn.weight", 1000), ("token_embd.weight", 777)]
    expected = write_gguf(tmp_path / "model.gguf", tensors, alignment=64, version=2, vocab=20)
    info = read_gguf_tables(tmp_path / "model.gguf")
    assert info["alignment"] == 64 and info["version"] == 2 and info["data_offset"] % 64 == 0
    assert info["tables"] == [{"name": "token_embd.weight", "offset": expected["token_embd.weight"][0], "size": 777}]


def test_a_large_tokenizer_is_read_quickly(tmp_path):
    write_gguf(tmp_path / "model.gguf", QWEN_LIKE, vocab=250_000)
    started = time.monotonic()
    info = read_gguf_tables(tmp_path / "model.gguf")
    assert info["table_bytes"] > 0
    assert time.monotonic() - started < 5.0


def test_a_model_without_a_table_and_separate_ranges(tmp_path):
    write_gguf(tmp_path / "plain.gguf", [("blk.0.attn.weight", 100), ("output.weight", 100)])
    assert read_gguf_tables(tmp_path / "plain.gguf")["tables"] == []
    assert merged_ranges([{"offset": 100, "size": 10}, {"offset": 0, "size": 10}, {"offset": 10, "size": 5},
                          {"offset": 200, "size": 0}]) == [(0, 15), (100, 10)]


@pytest.mark.parametrize("damage,needle", [
    (lambda data: b"GGML" + data[4:], "不是 GGUF"),
    (lambda data: data[:4] + struct.pack("<I", 1) + data[8:], "版本"),
    (lambda data: data[:200], "結束"),
    (lambda data: data[:24] + data[24:].replace(struct.pack("<I", 7) + b"\x01", struct.pack("<I", 99) + b"\x01", 1), "型別"),
])
def test_a_damaged_header_is_refused_with_a_reason(tmp_path, damage, needle):
    write_gguf(tmp_path / "model.gguf", QWEN_LIKE, vocab=10)
    data = (tmp_path / "model.gguf").read_bytes()
    (tmp_path / "bad.gguf").write_bytes(damage(data))
    with pytest.raises(GGUFError) as error:
        read_gguf_tables(tmp_path / "bad.gguf")
    assert needle in str(error.value)


def test_a_tensor_beyond_the_end_of_the_file_is_refused(tmp_path):
    write_gguf(tmp_path / "model.gguf", QWEN_LIKE, vocab=10)
    with open(tmp_path / "model.gguf", "r+b") as handle:
        handle.truncate(os.path.getsize(tmp_path / "model.gguf") - 3 * MIB)
    with pytest.raises(GGUFError, match="超出"):
        read_gguf_tables(tmp_path / "model.gguf")


# --- finding the model's file -------------------------------------------------------------


def test_model_names_map_to_both_manifest_layouts(tmp_path):
    directory = ModelsDir(tmp_path / "models")
    directory.manifest(("ollama.com", "library", "qwen4", "latest"), WEIGHTS)
    directory.manifest(("registry.ollama.ai", "example", "model", "q4_K_M"), OTHER, layout="manifests")
    directory.manifest(("hf.co", "org", "Repo-GGUF", "Q4_K_M"), PROJECTOR, layout="manifests")
    path = directory.path
    assert manifest_digests(path, "qwen4") == [WEIGHTS]
    assert manifest_digests(path, "qwen4:latest") == [WEIGHTS]
    assert manifest_digests(path, "library/qwen4:latest") == [WEIGHTS]
    assert manifest_digests(path, "registry.ollama.ai/library/qwen4") == [WEIGHTS]
    assert manifest_digests(path, "example/model:q4_K_M") == [OTHER]
    # Ollama compares names without case.
    assert manifest_digests(path, "Example/Model:Q4_K_M") == [OTHER]
    assert manifest_digests(path, "hf.co/org/Repo-GGUF:Q4_K_M") == [PROJECTOR]
    assert manifest_digests(path, "qwen4:other") == []
    for name in ("../../etc/passwd", "a/b/c/d", "localhost:5000/ns/model", "./x", "a/../b"):
        assert manifest_digests(path, name) == [], name
    assert manifest_parts("localhost:5000/ns/model:tag") is None


def test_a_manifest_with_a_bad_digest_or_no_weights_names_nothing(tmp_path):
    directory = ModelsDir(tmp_path / "models")
    target = tmp_path / "models" / "manifests-v2" / "ollama.com" / "library" / "x"
    target.mkdir(parents=True)
    (target / "latest").write_text(json.dumps({"layers": [
        {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:../../../etc/passwd"},
        {"mediaType": "application/vnd.ollama.image.projector", "digest": f"sha256:{PROJECTOR}"},
    ]}))
    (target / "broken").write_text("{not json")
    assert manifest_digests(directory.path, "x") == []
    assert manifest_digests(directory.path, "x:broken") == []
    with pytest.raises(ValueError):
        ollama_warm.blob_path(directory.path, "../x")


def test_the_from_lines_of_show_name_the_blobs():
    modelfile = (
        "# Modelfile generated by \"ollama show\"\n"
        f"FROM /root/.ollama/models/blobs/sha256-{WEIGHTS}\n"
        f"FROM /root/.ollama/models/blobs/sha256-{PROJECTOR}\n"
        f"TEMPLATE \"\"\"/blobs/sha256-{OTHER}\"\"\"\n"
        f"from /x/blobs/sha256-{WEIGHTS}\n"
    )
    assert modelfile_blob_digests(modelfile) == [WEIGHTS, PROJECTOR]
    assert modelfile_blob_digests(None) == [] and modelfile_blob_digests("FROM qwen4") == []


def test_the_models_directory_state(tmp_path):
    assert models_dir_state(None)["reason"] == "not_configured"
    assert models_dir_state(str(tmp_path / "missing"))["reason"] == "not_a_directory"
    (tmp_path / "empty").mkdir()
    assert models_dir_state(str(tmp_path / "empty"))["reason"] == "no_blobs"
    directory = ModelsDir(tmp_path / "models")
    state = models_dir_state(directory.path)
    assert state["reachable"] and state["reason"] is None and state["path"] == directory.path


# --- input ---------------------------------------------------------------------------------


@pytest.mark.parametrize("value,expected", [
    (None, (None, None)), ("", (None, None)), ("  ", (None, None)),
    ("300", ("300", 300)), (300, ("300", 300)), ("-1", ("-1", -1)), (-1, ("-1", -1)),
    ("10m", ("10m", "10m")), ("1H", ("1h", "1h")), ("30s", ("30s", "30s")), ("1h30m", ("1h30m", "1h30m")),
])
def test_keep_alive_values(value, expected):
    assert parse_keep_alive(value) == expected


@pytest.mark.parametrize("value", ["0", 0, "0m", "-5", "abc", "10 m", "1.5h", "10d", "m", True, 1.5, "9" * 50, "999999999999"])
def test_bad_keep_alive_values_are_refused(value):
    with pytest.raises(ValueError):
        parse_keep_alive(value)


def test_context_lengths():
    assert parse_num_ctx(None) is None and parse_num_ctx("") is None and parse_num_ctx(" ") is None
    assert parse_num_ctx("8192") == 8192 and parse_num_ctx(32768) == 32768 and parse_num_ctx(4096.0) == 4096
    for value in ("0", 0, -1, "1e4", "8k", True, 1.5, 10 ** 8):
        with pytest.raises(ValueError):
            parse_num_ctx(value)


def test_timeouts_default_and_follow_the_environment():
    assert timeouts_from_env({}) == {"load": 900.0, "unload": 30.0}
    assert timeouts_from_env({"OLLAMA_LOAD_TIMEOUT": "1800", "OLLAMA_UNLOAD_TIMEOUT": "x"}) == {"load": 1800.0, "unload": 30.0}
    assert timeouts_from_env({"OLLAMA_LOAD_TIMEOUT": "1", "OLLAMA_UNLOAD_TIMEOUT": "-3"}) == {"load": 10.0, "unload": 30.0}


# --- the load ---------------------------------------------------------------------------------


def test_a_load_reads_the_table_then_asks_ollama_without_a_prompt(models):
    with FakeOllama() as fake:
        load = service(fake.url, models.path)
        task = load.start("qwen4:latest", num_ctx="8192", keep_alive="10m")
        task = finished(load, task["id"])
    assert task["status"] == "completed", task["log"]
    preread = task["preread"]
    expected = read_gguf_tables(models.root / "blobs" / f"sha256-{WEIGHTS}")["table_bytes"]
    assert preread["state"] == "done" and preread["bytes_done"] == preread["bytes_total"] == expected
    assert preread["blob"] == WEIGHTS[:12] and [t["name"] for t in preread["tables"]] == [
        "per_layer_token_embd.weight", "token_embd.weight"]
    assert task["load"]["state"] == "done" and task["load"]["done_reason"] == "load"
    assert fake.calls("POST", "/api/generate") == [
        {"model": "qwen4:latest", "stream": False, "keep_alive": "10m", "options": {"num_ctx": 8192}}]
    assert "prompt" not in fake.calls("POST", "/api/generate")[0]
    assert task["residency"]["samples"] == 8 and task["residency"]["estimate"] in ("in_memory", "partly", "not_in_memory")
    assert task["num_ctx"] == 8192 and task["keep_alive"] == "10m"


def test_options_are_only_sent_when_given(models):
    with FakeOllama() as fake:
        load = service(fake.url, models.path)
        finished(load, load.start("qwen4:latest", keep_alive=-1)["id"])
        finished(load, load.start("qwen4:latest")["id"])
    assert fake.calls("POST", "/api/generate") == [
        {"model": "qwen4:latest", "stream": False, "keep_alive": -1},
        {"model": "qwen4:latest", "stream": False},
    ]


def test_the_table_is_skipped_but_the_model_still_loads(tmp_path, models):
    plain = ModelsDir(tmp_path / "plain")
    plain.blob(OTHER, [("blk.0.attn.weight", 4096), ("output.weight", 4096)])
    plain.manifest(("ollama.com", "library", "plain", "latest"), OTHER)
    cases = [
        (service, {"models_dir": ""}, "qwen4", "models_dir"),
        (service, {"models_dir": models.path, "load_preread": lambda: False}, "qwen4", "disabled"),
        (service, {"models_dir": plain.path}, "plain", "no_table"),
        (service, {"models_dir": models.path}, "missing:latest", "not_found"),
        (service, {"models_dir": models.path, "memory": lambda: {"available": 3 << 30, "limit": None}}, "qwen4", None),
        (service, {"models_dir": models.path, "memory": lambda: {"available": 1 << 30, "limit": None}}, "qwen4", "memory"),
        (service, {"models_dir": models.path, "memory": lambda: {"available": None, "limit": 1 << 30}}, "qwen4", "memory_limit"),
    ]
    with FakeOllama() as fake:
        for make, options, name, reason in cases:
            load = make(fake.url, **options)
            task = finished(load, load.start(name)["id"])
            assert task["status"] == "completed", (reason, task["log"])
            assert task["load"]["state"] == "done"
            if reason is None:
                assert task["preread"]["state"] == "done"
            else:
                assert task["preread"]["state"] == "skipped" and task["preread"]["reason"] == reason, task["preread"]
                assert task["preread"]["detail"]
                assert any("不先讀查表" in line for line in task["log"]), task["log"]
            if reason == "models_dir":
                assert task["preread"]["dir_reason"] == "not_configured"
            if reason in ("memory", "memory_limit"):
                memory = task["preread"]["memory"]
                assert memory["needed"] == task["preread"]["bytes_total"] + (2 << 30) and memory["reserve"] == 2 << 30
    assert len(fake.calls("POST", "/api/generate")) == len(cases)


def test_a_damaged_model_file_is_recorded_and_the_model_still_loads(models):
    (models.root / "blobs" / f"sha256-{WEIGHTS}").write_bytes(b"GGUF" + b"\xff" * 64)
    with FakeOllama() as fake:
        load = service(fake.url, models.path)
        task = finished(load, load.start("qwen4")["id"])
    assert task["status"] == "completed"
    assert task["preread"]["state"] == "failed" and "GGUF" in task["preread"]["detail"]
    assert len(fake.calls("POST", "/api/generate")) == 1


def test_without_a_manifest_the_from_lines_of_show_find_the_weights(tmp_path):
    directory = ModelsDir(tmp_path / "models")
    directory.blob(WEIGHTS)
    directory.blob(PROJECTOR, [("v.patch_embd.weight", 4096), ("mm.0.weight", 4096)], architecture="clip")
    modelfile = f"FROM /root/.ollama/models/blobs/sha256-{PROJECTOR}\nFROM /root/.ollama/models/blobs/sha256-{WEIGHTS}\n"
    with FakeOllama(modelfiles={"odd/name:tag": modelfile}) as fake:
        load = service(fake.url, directory.path)
        task = finished(load, load.start("odd/name:tag")["id"])
        info = load.lookup_table("odd/name:tag", modelfile_blob_digests(modelfile))
    assert task["preread"]["state"] == "done" and task["preread"]["blob"] == WEIGHTS[:12]
    assert info["status"] == "ok" and info["source"] == "modelfile" and info["blob"] == WEIGHTS[:12]


def test_ollama_errors_fail_the_load(models):
    answers = iter([(404, {"error": "model 'qwen4' not found"}), (500, {"error": "out of memory"}),
                    (200, {"error": "something"}), (200, "text")])
    with FakeOllama(generate=lambda handler, body: next(answers)) as fake:
        load = service(fake.url, models.path)
        kinds = [finished(load, load.start("qwen4")["id"]) for _ in range(4)]
    assert [task["error_kind"] for task in kinds] == ["not_found", "ollama_error", "ollama_error", "ollama_error"]
    assert "not found" in kinds[0]["error"] and "out of memory" in kinds[1]["error"]
    assert all(task["status"] == "failed" and task["preread"]["state"] == "done" for task in kinds)
    unreachable = service("http://127.0.0.1:1", models.path)
    task = finished(unreachable, unreachable.start("qwen4")["id"])
    assert task["status"] == "failed" and task["error_kind"] == "ollama_unreachable"


def test_a_load_that_takes_too_long_is_given_up_honestly(models):
    release = threading.Event()

    def slow(handler, body):
        handler.hold(release)
        return None

    with FakeOllama(generate=slow) as fake:
        load = service(fake.url, models.path, timeouts={"load": 0.5, "unload": 1.0})
        try:
            task = finished(load, load.start("qwen4")["id"])
        finally:
            release.set()
    assert task["status"] == "failed" and task["error_kind"] == "load_timeout"
    assert task["load"]["state"] == "unknown" and "可能仍在載入" in task["error"]


# --- protections ---------------------------------------------------------------------------------


def test_a_running_gpu_task_needs_a_confirmation(models):
    jobs = ["Heretic 任務 out（執行中）"]
    with FakeOllama() as fake:
        load = service(fake.url, models.path, gpu_busy=lambda: list(jobs))
        with pytest.raises(LoadRefused) as refused:
            load.start("qwen4")
        assert refused.value.status_code == 409 and refused.value.status == "gpu_busy"
        assert refused.value.body()["jobs"] == jobs and "VRAM" in refused.value.message
        assert load.snapshots() == [] and fake.requests == []
        task = finished(load, load.start("qwen4", confirm_gpu=True)["id"])
    assert task["status"] == "completed" and task["confirm_gpu"] is True
    assert any("確認" in line for line in task["log"])


def test_a_gpu_task_that_starts_during_the_read_stops_the_load(models, monkeypatch):
    gate = Gate(monkeypatch)
    jobs = []
    with FakeOllama() as fake:
        load = service(fake.url, models.path, gpu_busy=lambda: list(jobs))
        task = load.start("qwen4")
        assert gate.entered.wait(PATIENCE)
        jobs.append("評測任務（m）")
        gate.release.set()
        task = finished(load, task["id"])
    assert task["status"] == "failed" and task["error_kind"] == "gpu_busy"
    assert task["preread"]["state"] == "done" and task["load"]["state"] == "skipped"
    assert fake.calls("POST", "/api/generate") == []


def test_one_load_per_model_at_a_time(models, monkeypatch):
    gate = Gate(monkeypatch)
    with FakeOllama() as fake:
        load = service(fake.url, models.path)
        first = load.start("qwen4:latest")
        try:
            assert gate.entered.wait(PATIENCE)
            for name in ("qwen4:latest", "qwen4", "QWEN4", "library/qwen4"):
                with pytest.raises(LoadRefused) as refused:
                    load.start(name)
                assert refused.value.status == "busy" and refused.value.body()["task"]["id"] == first["id"]
            # The model counts as in use for the delete guard meanwhile.
            assert load.in_use() == {"qwen4:latest": "WebUI 正在載入此模型（qwen4:latest）"}
            manager = OllamaModelService(fake.url, timeouts={"list": 2, "show": 2, "delete": 2, "rename": 2},
                                         in_use=load.in_use)
            status, body = run(manager.delete_model(None, "qwen4"))
            assert status == 409 and body["status"] == "in_use"
            # And it cannot be unloaded while it loads.
            status, body = run(load.unload(None, "qwen4"))
            assert status == 409 and body["status"] == "loading"
        finally:
            gate.release.set()
        assert finished(load, first["id"])["status"] == "completed"
    assert load.in_use() == {}


def test_two_tags_of_one_file_do_not_read_it_twice_at_once(models, monkeypatch):
    gate = Gate(monkeypatch)
    with FakeOllama() as fake:
        load = service(fake.url, models.path)
        first = load.start("qwen4:latest")
        assert gate.entered.wait(PATIENCE)
        second = load.start("qwen4:q4")
        wait_until(lambda: load.snapshot(second["id"])["status"] == "waiting")
        assert any("等待" in line for line in load.snapshot(second["id"])["log"])
        gate.release.set()
        first, second = finished(load, first["id"]), finished(load, second["id"])
    assert first["status"] == second["status"] == "completed"
    assert gate.most == 1
    assert first["preread"]["state"] == "done"
    assert second["preread"]["state"] == "skipped" and second["preread"]["reason"] == "shared"
    assert second["preread"]["shared_with"] == "qwen4:latest"
    assert gate.bytes == first["preread"]["bytes_total"]
    assert len(fake.calls("POST", "/api/generate")) == 2


def test_cancel_during_the_read_stops_at_once_and_sends_nothing(models, monkeypatch):
    gate = Gate(monkeypatch)
    with FakeOllama() as fake:
        load = service(fake.url, models.path)
        task = load.start("qwen4")
        assert gate.entered.wait(PATIENCE)
        assert load.cancel(task["id"])["status"] == "cancelling"
        gate.release.set()
        task = finished(load, task["id"])
    assert task["status"] == "cancelled" and task["error"] is None
    assert task["preread"]["state"] == "cancelled"
    assert 0 < task["preread"]["bytes_done"] < task["preread"]["bytes_total"]
    assert task["load"]["state"] == "cancelled"
    assert fake.calls("POST", "/api/generate") == []
    assert any("沒有請 Ollama 載入" in line for line in task["log"])
    with pytest.raises(LoadRefused) as refused:
        load.cancel(task["id"])
    assert refused.value.status == "not_active"
    with pytest.raises(KeyError):
        load.cancel("nope")


def test_cancel_during_the_load_says_ollama_may_still_finish(models):
    release = threading.Event()

    def held(handler, body):
        handler.hold(release)
        return None

    with FakeOllama(generate=held) as fake:
        load = service(fake.url, models.path, timeouts={"load": 30.0, "unload": 1.0})
        task = load.start("qwen4")
        try:
            wait_until(lambda: fake.calls("POST", "/api/generate"))
            wait_until(lambda: load.snapshot(task["id"])["load"]["state"] == "running")
            load.cancel(task["id"])
            task = finished(load, task["id"])
            assert fake.disconnected.wait(PATIENCE)
        finally:
            release.set()
    assert task["status"] == "cancelled"
    assert task["load"]["state"] == "unknown" and task["load"]["reason"] == "cancelled"
    assert any("Ollama 可能仍會把模型載入完成" in line for line in task["log"])


def test_finished_tasks_can_be_dismissed_and_old_ones_are_dropped(models, monkeypatch):
    monkeypatch.setattr(ollama_warm, "FINISHED_KEPT", 2)
    with FakeOllama() as fake:
        load = service(fake.url, models.path, load_preread=lambda: False)
        ids = [finished(load, load.start("qwen4")["id"])["id"] for _ in range(3)]
        load.start("other")  # pruning happens when a task starts
        finished(load, load.snapshots()[0]["id"])
    kept = [task["id"] for task in load.snapshots()]
    assert ids[0] not in kept and ids[2] in kept
    load.dismiss(ids[2])
    assert ids[2] not in [task["id"] for task in load.snapshots()]
    with pytest.raises(KeyError):
        load.dismiss(ids[2])


# --- unload ------------------------------------------------------------------------------------


def test_unload(models):
    with FakeOllama() as fake:
        load = service(fake.url, models.path)
        status, body = run(load.unload(None, "qwen4:latest"))
        assert status == 200 and body["status"] == "ok" and body["done_reason"] == "unload"
        assert fake.calls("POST", "/api/generate") == [{"model": "qwen4:latest", "keep_alive": 0, "stream": False}]
        fake.generate = lambda handler, body: (404, {"error": "model 'x' not found"})
        status, body = run(load.unload(None, "x"))
        assert status == 404 and body["status"] == "not_found"
        fake.generate = lambda handler, body: (500, {"error": "boom"})
        status, body = run(load.unload(None, "x"))
        assert status == 502 and "boom" in body["detail"]
        busy = service(fake.url, models.path, in_use=lambda: {"qwen4": "評測任務正在使用此模型（qwen4）"})
        status, body = run(busy.unload(None, "qwen4:latest"))
        assert status == 409 and body["status"] == "in_use"
    status, body = run(service("http://127.0.0.1:1").unload(None, "qwen4"))
    assert status == 503 and body["status"] == "unreachable"
    with pytest.raises(ValueError):
        run(load.unload("ollama:11434", "qwen4"))


# --- the details and the list -----------------------------------------------------------------------


def test_the_details_show_the_table_and_an_estimate(models):
    load = service("http://127.0.0.1:1", models.path)
    info = load.lookup_table("qwen4")
    assert info["status"] == "ok" and info["source"] == "manifest" and info["architecture"] == "testarch"
    assert [t["name"] for t in info["tensors"]] == ["per_layer_token_embd.weight", "token_embd.weight"]
    assert info["badge"] is False  # a few MiB: an ordinary model is not marked
    residency = info["residency"]
    assert residency["samples"] == 8 and 0 <= residency["slow"] <= 8 and residency["median_ms"] >= 0
    assert service("http://127.0.0.1:1", "").lookup_table("qwen4")["status"] == "unavailable"
    assert load.lookup_table("missing")["status"] == "not_found"


def test_a_table_of_a_gib_or_more_is_marked(tmp_path):
    directory = ModelsDir(tmp_path / "models")
    directory.blob(WEIGHTS, [("per_layer_token_embd.weight", BADGE_BYTES), ("token_embd.weight", MIB),
                             ("blk.0.weight", MIB)], sparse=True)
    directory.manifest(("ollama.com", "library", "big", "latest"), WEIGHTS)
    load = service("http://127.0.0.1:1", directory.path)
    assert load.cached_tables(["big"]) == {}  # nothing read yet: the list stays cheap
    info = load.lookup_table("big", probe=False)
    assert info["badge"] is True and info["size"] >= BADGE_BYTES and info["residency"] is None
    assert load.cached_tables(["big", "unknown"]) == {"big": {k: info[k] for k in ("size", "badge", "tensors")}}


def test_headers_are_cached_by_digest_and_kept_in_a_file(models, tmp_path, monkeypatch):
    cache = tmp_path / "headers.json"
    first = service("http://127.0.0.1:1", models.path, cache_path=cache)
    assert first.lookup_table("qwen4", probe=False)["status"] == "ok"
    assert WEIGHTS in json.loads(cache.read_text())

    def refuse(_path):
        raise GGUFError("the header was read again")

    monkeypatch.setattr(ollama_warm, "read_gguf_tables", refuse)
    second = service("http://127.0.0.1:1", models.path, cache_path=cache)
    assert second.lookup_table("qwen4:q4", probe=False)["status"] == "ok"
    # A blob of another size than the one parsed is read again.
    with open(models.root / "blobs" / f"sha256-{WEIGHTS}", "ab") as handle:
        handle.write(b"\0")
    assert HeaderCache(cache).get(WEIGHTS, os.path.getsize(models.root / "blobs" / f"sha256-{WEIGHTS}")) is None
    again = second.lookup_table("qwen4", probe=False)
    assert again["status"] == "error" and "read again" in again["detail"]


def test_the_estimate_counts_slow_reads(tmp_path, monkeypatch):
    path = tmp_path / "file"
    path.write_bytes(b"x" * (64 * 1024))
    result = probe_residency(path, [(0, 64 * 1024)], samples=10)
    assert result["samples"] == 10 and result["planned"] == 10 and result["estimate"] in ("in_memory", "partly", "not_in_memory")
    real = os.pread

    def slow(descriptor, size, offset):
        time.sleep(0.003)
        return real(descriptor, size, offset)

    monkeypatch.setattr(ollama_warm.os, "pread", slow)
    result = probe_residency(path, [(0, 64 * 1024)], samples=10)
    assert result["slow"] == 10 and result["estimate"] == "not_in_memory" and result["median_ms"] >= 3
    result = probe_residency(path, [(0, 64 * 1024)], samples=1000, budget=0.05)
    assert 1 <= result["samples"] < 1000


def test_annotations_never_wait_long(models, monkeypatch):
    load = service("http://127.0.0.1:1", models.path)
    load.lookup_table("qwen4", probe=False)
    listed = [{"name": "qwen4:latest"}, {"name": "unknown:latest"}]
    run(load.annotate_models(listed))
    assert listed[0]["lookup_table"]["size"] > 0 and listed[1]["lookup_table"] is None
    monkeypatch.setattr(ollama_warm, "ANNOTATE_SECONDS", 0.05)
    monkeypatch.setattr(load, "cached_tables", lambda names: time.sleep(0.5) or {})
    listed = [{"name": "qwen4:latest"}]
    run(load.annotate_models(listed))
    assert listed == [{"name": "qwen4:latest", "lookup_table": None}]


# --- the WebUI's side ------------------------------------------------------------------------------


def test_gpu_tasks_are_found(monkeypatch):
    import app.main as main_module
    from app.eval_manager import EvalRun

    job = main_module.Job(id="j", status="running", request={}, output_directory="/outputs/model-heretic-abc123",
                          created_at="2026-12-15T00:00:00+00:00")
    done = main_module.Job(id="k", status="completed", request={}, output_directory="/outputs/old",
                           created_at="2026-12-14T00:00:00+00:00")
    monkeypatch.setattr(main_module.manager, "jobs", {"j": job, "k": done})
    monkeypatch.setattr(main_module.eval_manager, "runs", {
        "e": EvalRun(id="e", status="running", created_at="now", model_source="m", model_path="/models/m",
                     tasks=["gsm8k"], backend="hf"),
    })
    jobs = main_module.gpu_jobs_running()
    assert len(jobs) == 2 and "model-heretic-abc123" in jobs[0] and "/models/m" in jobs[1]
    # An evaluation against another machine's Ollama does not use this GPU.
    monkeypatch.setattr(main_module.manager, "jobs", {"k": done})
    monkeypatch.setattr(main_module.eval_manager, "runs", {
        "e": EvalRun(id="e", status="running", created_at="now", model_source="m", model_path="m:latest",
                     tasks=["gsm8k"], backend="ollama", base_url="http://192.0.2.1:11434"),
    })
    assert main_module.gpu_jobs_running() == []


def test_endpoints(monkeypatch, tmp_path, models):
    import app.main as main_module
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main_module, "settings_store", main_module.SettingsStore(tmp_path / "settings.json"))
    jobs = []
    with FakeOllama() as fake:
        load = service(
            fake.url, models.path,
            load_preread=lambda: main_module.settings_store.get_value(ollama_warm.PREREAD_SETTING),
            save_preread=lambda value: main_module.settings_store.set_value(ollama_warm.PREREAD_SETTING, value),
            gpu_busy=lambda: list(jobs), in_use=main_module.ollama_models_in_use,
        )
        monkeypatch.setattr(main_module, "ollama_load_service", load)
        monkeypatch.setattr(main_module, "ollama_model_service", OllamaModelService(
            fake.url, timeouts={"list": 2, "show": 2, "delete": 2, "rename": 2},
            in_use=main_module.ollama_models_in_use,
        ))
        client = TestClient(main_module.app)

        status = client.get("/api/ollama/manager/load").json()
        assert status["tasks"] == [] and status["preread"] is True and status["models_dir"]["reachable"] is True
        assert status["timeouts"] == {"load": 5.0, "unload": 2.0} and status["badge_bytes"] == BADGE_BYTES
        saved = client.put("/api/ollama/manager/load/settings", json={"preread": False}).json()
        assert saved["preread"] is False and main_module.settings_store.get_value("ollama_load_preread") is False
        assert client.get("/api/ollama/manager/load").json()["preread"] is False
        client.put("/api/ollama/manager/load/settings", json={"preread": True})
        assert client.put("/api/ollama/manager/load/settings", json={}).status_code == 422

        bad = client.post("/api/ollama/manager/load", json={"name": "qwen4", "keep_alive": "soon"})
        assert bad.status_code == 400 and "保持載入" in bad.json()["detail"]
        assert client.post("/api/ollama/manager/load", json={"name": "qwen4", "num_ctx": "0"}).status_code == 400
        assert client.post("/api/ollama/manager/load", json={"name": "qwen4", "base_url": "ollama"}).status_code == 400
        assert client.post("/api/ollama/manager/load", json={}).status_code == 422

        jobs.append("Heretic 任務 out（執行中）")
        refused = client.post("/api/ollama/manager/load", json={"name": "qwen4"})
        assert refused.status_code == 409 and refused.json()["status"] == "gpu_busy"
        assert refused.json()["jobs"] == jobs and refused.json()["detail"]
        started = client.post("/api/ollama/manager/load", json={
            "name": "qwen4:latest", "num_ctx": 4096, "keep_alive": "5m", "confirm_gpu": True})
        assert started.status_code == 202
        task_id = started.json()["task"]["id"]
        task = wait_until(lambda: (t := client.get(f"/api/ollama/manager/load/{task_id}").json()["task"])["active"] is False and t)
        assert task["status"] == "completed" and task["preread"]["state"] == "done", task["log"]
        assert fake.calls("POST", "/api/generate")[-1] == {
            "model": "qwen4:latest", "stream": False, "keep_alive": "5m", "options": {"num_ctx": 4096}}
        assert client.get("/api/ollama/manager/load").json()["tasks"][0]["id"] == task_id
        assert client.post(f"/api/ollama/manager/load/{task_id}/cancel").status_code == 409
        assert client.get("/api/ollama/manager/load/nope").status_code == 404
        assert client.post("/api/ollama/manager/load/nope/cancel").status_code == 404

        # The list marks the table now known; the details read it and estimate.
        listed = client.get("/api/ollama/manager/models").json()
        by_name = {model["name"]: model for model in listed["models"]}
        assert by_name["qwen4:latest"]["lookup_table"]["size"] > 0 and by_name["qwen4:latest"]["loaded"] is True
        assert by_name["qwen4:latest"]["loaded_context_length"] == 8192 and by_name["other:latest"]["lookup_table"] is None
        fake.modelfiles["qwen4:latest"] = f"FROM /root/.ollama/models/blobs/sha256-{WEIGHTS}\n"
        shown = client.get("/api/ollama/manager/model", params={"name": "qwen4:latest"}).json()
        assert shown["blob_digests"] == [WEIGHTS]
        assert shown["lookup_table"]["status"] == "ok" and shown["lookup_table"]["residency"]["samples"] == 8

        assert client.delete(f"/api/ollama/manager/load/{task_id}").json() == {"status": "ok"}
        assert client.delete(f"/api/ollama/manager/load/{task_id}").status_code == 404

        unloaded = client.post("/api/ollama/manager/unload", json={"name": "qwen4:latest"})
        assert unloaded.status_code == 200 and unloaded.json()["done_reason"] == "unload"
        assert client.post("/api/ollama/manager/unload", json={"name": "x", "base_url": "nope"}).status_code == 400


def test_the_load_dialog_and_its_strings_are_wired_into_the_page():
    import re
    from pathlib import Path

    static = Path(__file__).resolve().parent.parent / "app" / "static"
    page = (static / "index.html").read_text(encoding="utf-8")
    panel = (static / "ollama-models.js").read_text(encoding="utf-8")
    for element in ("ollamaLoadModal", "ollamaLoadDialog", "ollamaLoadCtx", "ollamaLoadKeep", "ollamaLoadPreread",
                    "ollamaLoadMount", "ollamaLoadConfirm", "ollamaLoadCancel", "ollamaLoadError", "ollamaLoadOther"):
        assert f'id="{element}"' in page and f"#{element}" in panel, element
    # The mount example uses a placeholder, never a real host path.
    assert "/path/to/ollama/models:/ollama-models:ro" in page
    catalog = (static / "i18n.js").read_text(encoding="utf-8")
    blocks = re.split(r"\n  '?(?:zh-TW|zh-CN|en|ja)'?: \{", catalog)[1:]
    assert len(blocks) == 4
    keys = set(re.findall(r"t\('(ol\w+)'", panel)) | set(re.findall(r'data-i18n(?:-placeholder)?="(ol\w+)"', page))
    families = {
        "olStatus_": ("preparing", "waiting", "reading", "loading", "cancelling", "completed", "failed", "cancelled"),
        "olState_": ("pending", "running", "done", "skipped", "failed", "cancelled", "unknown"),
        "olSkip_": ("disabled", "models_dir", "not_found", "no_table", "memory", "memory_limit", "shared"),
        "olDirReason_": ("not_configured", "not_a_directory", "no_blobs", "unreadable"),
        "olLoadUnknown_": ("cancelled", "timeout", "disconnected"),
        "olResidency_": ("in_memory", "partly", "not_in_memory"),
        "olDone_": ("completed", "failed", "cancelled"),
    }
    keys |= {prefix + value for prefix, values in families.items() for value in values}
    assert len(keys) > 60
    for block in blocks:
        missing = [key for key in keys if f" {key}:'" not in block]
        assert not missing, missing
    # Every status, step state and skip reason the server can report has its words.
    assert set(families["olStatus_"]) == set(ollama_warm.ACTIVE) | set(ollama_warm.FINISHED)
