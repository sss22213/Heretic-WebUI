"""Independent model copies, including an Ollama store with a vision projector."""

import hashlib
import json
import struct
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.main as main
import app.model_copy as mc
from app.ollama_warm import blob_path, read_gguf_tables


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "model_copies", mc.ModelCopies())
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "output_rename_conflict", lambda old, new: None)
    monkeypatch.setattr(main.ollama_load_service, "models_dir", str(tmp_path))
    return TestClient(main.app)


def finish(client, status="completed"):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = client.get("/api/model-copy").json()
        if job["status"] not in ("running", "cancelling"):
            assert job["status"] == status, job
            return job
        time.sleep(.01)
    pytest.fail("Copy job timed out")


def make_output(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    (source / "model.safetensors").write_bytes(b"weights")
    return source


def start(client, name="duplicate"):
    return client.post("/api/outputs/original/copy", json={"new_name": name})


def test_new_folder_has_separate_shards_and_settings(client, tmp_path):
    source = make_output(tmp_path)
    (source / "second.safetensors").write_bytes(b"second")
    index = {"weight_map": {"x": "model.safetensors", "y": "second.safetensors"}}
    (source / "model.safetensors.index.json").write_text(json.dumps(index))
    for name in ("config.json", "tokenizer.json", ".heretic-system.json", "chat_template.jinja.bak"):
        (source / name).write_text("自訂提示詞")
    cache = tmp_path / ".gguf" / source.name
    cache.mkdir(parents=True)
    (cache / "q4.gguf").write_bytes(b"cache")
    assert client.get("/api/model-copy").json() is None
    assert start(client).status_code == 202
    job = finish(client)
    target = tmp_path / "duplicate"
    assert job["done"] == job["total"] > 0
    assert not (cache.parent / target.name).exists()
    for item in source.iterdir():
        copy = target / item.name
        assert copy.read_bytes() == item.read_bytes()
        assert not copy.samefile(item)
    (target / "model.safetensors").write_bytes(b"edited")
    assert (source / "model.safetensors").read_bytes() == b"weights"
    assert start(client).status_code == 409
    assert start(client, "original").status_code == 400
    assert start(client, "../escape").status_code == 400
    assert (target / "model.safetensors").read_bytes() == b"edited"


@pytest.mark.parametrize("reason", ["symlink", "space", "external"])
def test_invalid_source_or_no_space_leaves_no_partial_files(client, tmp_path, monkeypatch, reason):
    source = make_output(tmp_path)
    if reason == "symlink":
        (source / "config.json").symlink_to(source / "model.safetensors")
    elif reason == "external":
        (tmp_path / "outside").write_bytes(b"other")
        (source / "model.safetensors.index.json").write_text('{"weight_map":{"x":"../outside"}}')
    else:
        monkeypatch.setattr(mc.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    assert start(client).status_code == 202
    assert finish(client, "failed")["error"]
    assert not (tmp_path / "duplicate").exists()
    assert not list(tmp_path.glob(".model-copy-*"))


def test_cancel_discards_staging_and_reserves_names(client, tmp_path, monkeypatch):
    source = make_output(tmp_path)
    paused, resume = threading.Event(), threading.Event()
    original = mc.shutil.copystat

    def pause(*args):
        original(*args)
        paused.set()
        assert resume.wait(5)

    monkeypatch.setattr(mc.shutil, "copystat", pause)
    job = start(client).json()
    try:
        assert paused.wait(5)
        assert not (tmp_path / "duplicate").exists()
        assert start(client, "another").status_code == 409
        assert client.delete("/api/outputs/original").status_code == 409
        assert client.post("/api/outputs/original/rename", json={"new_name": "other"}).status_code == 409
        assert client.post("/api/model-copy/other/cancel").status_code == 409
        assert client.post(f"/api/model-copy/{job['id']}/cancel").status_code == 200
    finally:
        resume.set()
    finish(client, "cancelled")
    assert list(tmp_path.iterdir()) == [source]


def tiny_gguf(alignment=32, value=3):
    key = b"general.alignment"
    header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 1, len(key)) + key + struct.pack("<II", 4, alignment)
    tensor = struct.pack("<Q", 1) + b"x" + struct.pack("<IQIQ", 1, 1, 0, 0)
    return header + tensor + bytes(-(len(header) + len(tensor)) % alignment) + struct.pack("<f", value)


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


class Store:
    def __init__(self, root):
        self.root = root
        (root / "blobs").mkdir()
        self.names = {}
        self.options = {}
        self.config = self.layer("config", b'{"model_format":"gguf","renderer":"glimmer-1.5","parser":"glimmer"}')
        self.settings = [
            self.layer("system", "繁體中文".encode()), self.layer("params", b'{"temperature":0.2}'),
            self.layer("template", b"{{ .Prompt }}"), self.layer("license", b"license text"),
        ]
        self.originals = [self.layer("model", tiny_gguf(32)), self.layer("projector", tiny_gguf(256, 4))]
        self.save("original", self.originals)

    def layer(self, kind, data):
        blob_path(str(self.root), digest(data)[7:]).write_bytes(data)
        return dict(mediaType="application/vnd.ollama.image." + kind, digest=digest(data), size=len(data))

    def save(self, name, weights):
        path = self.root / "manifests-v2/ollama.com/library" / name / "latest"
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps({"config": self.config, "layers": weights + self.settings}).encode()
        path.write_bytes(data)
        self.names[name + ":latest"] = digest(data)[7:]

    def tags(self):
        return {"models": [dict(name=name, digest=d) for name, d in self.names.items()]}

    def blob_exists(self, d):
        return blob_path(str(self.root), d[7:]).exists()

    def upload_chunks(self, name, size, d, chunks, progress):
        data = b"".join(chunks)
        assert size == len(data) and digest(data) == d
        with blob_path(str(self.root), d[7:]).open("xb") as f:
            f.write(data)
        progress(size, size)

    def create(self, name, files, quantize, options):
        assert quantize is None
        self.options = options
        self.weights = []
        for layer, file in zip(self.originals, ["model.gguf", "mmproj.gguf"]):
            path = blob_path(str(self.root), files[file][7:])
            self.weights.append(dict(layer, digest=files[file], size=path.stat().st_size))
        self.save(name, self.weights)
        return {"status": "success"}


def test_ollama_copies_every_weight_including_projector_and_keeps_options(client, tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "OllamaClient", lambda *args, **kwargs: store)
    url = "/api/ollama/manager/model/copy"
    body = dict(name="original:latest", new_name="duplicate")
    assert client.post(url, json=dict(body, base_url="https://another.invalid")).status_code == 400
    assert client.post(url, json=dict(body, new_name="ollama.com/library/ORIGINAL")).status_code == 400
    assert client.post(url, json=body).status_code == 202
    job = finish(client)
    assert job["total"] == job["done"] > 0
    assert store.options == dict(renderer="glimmer-1.5", parser="glimmer", system="繁體中文",
                                 parameters={"temperature": .2}, template="{{ .Prompt }}", license=["license text"])
    for original, new in zip(store.originals, store.weights):
        paths = [blob_path(str(tmp_path), layer["digest"][7:]) for layer in (original, new)]
        assert not paths[0].samefile(paths[1])
        assert paths[0].read_bytes()[24:] == paths[1].read_bytes()[len(mc.gguf_prefix(paths[0])):]
        tensors = [p.read_bytes()[read_gguf_tables(p)["data_offset"]:] for p in paths]
        assert tensors[0] == tensors[1]
    assert client.post(url, json=body).status_code == 202
    assert "同名" in finish(client, "failed")["error"]


def test_ollama_refuses_corrupt_weights_and_shared_results(tmp_path):
    store = Store(tmp_path)
    job = mc.CopyJob("ollama", "original:latest", "copy")
    old = blob_path(str(tmp_path), store.originals[0]["digest"][7:])
    old.write_bytes(tiny_gguf(value=42))
    with pytest.raises(ValueError, match="原始 Ollama 權重"):
        mc.copy_ollama(job, tmp_path, store, mc.ModelCopies())
    assert list(store.names) == ["original:latest"]
    old.write_bytes(tiny_gguf())
    store.create = lambda name, *_: store.save(name, store.originals) or {"status": "success"}
    with pytest.raises(RuntimeError, match="獨立權重驗證失敗"):
        mc.copy_ollama(job, tmp_path, store, mc.ModelCopies())


def test_reimport_of_local_copy_keeps_ggufs_independent(client, tmp_path, monkeypatch):
    from app.ollama_import import OllamaImportManager

    source = make_output(tmp_path)
    assert start(client).status_code == 202
    finish(client)
    output = tmp_path / "duplicate"
    assert not (source / mc.INDEPENDENT_COPY_MARKER).exists()
    assert (output / mc.INDEPENDENT_COPY_MARKER).is_file()

    manager = OllamaImportManager(tmp_path, tmp_path / "data")
    entries = {m["name"]: m for m in manager.list_outputs()}
    assert entries["original"]["recommended_format"] == "safetensors"
    assert entries["duplicate"]["recommended_format"] == "gguf"
    store = Store(tmp_path)
    args = ("duplicate", "new", "http://localhost:11434", None, "FROM .")
    with pytest.raises(ValueError, match="GGUF"):
        manager.start(*args, import_format="safetensors")
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    item = manager.start(*args)
    assert item.independent_copy and item.resolved_format == "gguf"
    files = [tmp_path / "model.gguf", tmp_path / "mmproj.gguf"]
    for path, data in zip(files, (tiny_gguf(), tiny_gguf(256, 4))):
        path.write_bytes(data)
    previous = {digest(p.read_bytes()) for p in files}
    for _ in range(2):
        item.bytes_total = sum(p.stat().st_size for p in files)
        uploaded = manager._upload_files(item, store, files)
        assert item.bytes_total == item.bytes_completed
        assert not previous.intersection(uploaded.values())
        previous.update(uploaded.values())
        for path in files:
            new = blob_path(str(tmp_path), uploaded[path.name][7:])
            assert path.read_bytes()[read_gguf_tables(path)["data_offset"]:] == new.read_bytes()[read_gguf_tables(new)["data_offset"]:]


@pytest.mark.parametrize("text", ["新的系統提示詞\n第二行", ""])
def test_ollama_editor_preserves_source_and_edits_system_only_on_independent_copy(client, tmp_path, monkeypatch, text):
    store = Store(tmp_path)
    monkeypatch.setattr(main, "OllamaClient", lambda *args, **kwargs: store)
    url = "/api/ollama/manager/model"
    name = "original:latest"
    data = dict(name=name, digest=store.names[name])
    preview = client.get(url + "/system-prompt", params=data).json()
    assert preview["original"] == "繁體中文" and preview["preview_id"] == store.names[name]
    assert client.get(url + "/system-prompt", params=dict(data, digest="0"*64)).status_code == 400
    body = dict(name=name, new_name="edited", prompt=dict(text=text, preview_id="0"*64))
    assert client.post(url + "/copy", json=body).status_code == 202
    assert "已變更" in finish(client, "failed")["error"]
    assert list(store.names) == [name]
    create = store.create

    def with_prompt(target, files, quantize, options):
        store.settings = store.settings[1:]
        if text:
            store.settings.append(store.layer("system", text.encode()))
        return create(target, files, quantize, options)

    store.create = with_prompt
    body["prompt"]["preview_id"] = preview["preview_id"]
    assert client.post(url + "/copy", json=body).status_code == 202
    job = finish(client)
    assert "prompt" not in job and "text" not in job
    assert store.options.get("system", "") == text
    assert store.options["renderer"] == "glimmer-1.5"
    assert client.get(url + "/system-prompt", params=data).json() == preview
    assert all(a["digest"] != b["digest"] for a, b in zip(store.originals, store.weights))
