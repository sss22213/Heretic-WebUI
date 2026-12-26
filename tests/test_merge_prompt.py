"""The optional system prompt follows a merged output, never its base."""

import ast
import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import main
from app.lora_manager import LoRAManager, preview_merge_prompt
from app.lora_merge import copy_auxiliary_files
from app.merge_prompt import SAVED_SYSTEM, MergePrompt, plan_prompt, saved_system, templates
from app.ollama_import import OllamaImportManager, importable_files, mtp_modelfile_options, parse_modelfile


MUSE = """{%- set sys = namespace(parts=['My identity', 'Knowledge cutoff: ' ~ cutoff_date ~ '.']) -%}
{%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ effort] -%}
{{- sys.parts | join('\\n\\n') -}}"""
QWEN = """class Qwen4ChatEncoder:
    def encode(self, messages, preserve_thinking, reasoning_effort):
        msgs = self.normalize_messages(messages, preserve_thinking=preserve_thinking)
        effort = self.REASONING_INSTRUCTIONS.get(reasoning_effort)
        msgs.insert(0, {"role": "system", "content": effort})
        return msgs
"""
CHAT = """{% for m in messages %}{% if m.role == 'system' %}SYS{% endif %}{{ m.content }}{% endfor %}"""
TEXT = """用繁體中文 'x' \\ {{ 7*7 }} {% endfor %}
PARAMETER temperature 0
"結尾" """.strip()


def model(path, template=MUSE):
    path.mkdir(parents=True)
    (path / "model.safetensors").write_bytes(b"weights")
    (path / "config.json").write_text("{}")
    if template:
        (path / "chat_template.jinja").write_text(template)
    return path


@pytest.mark.parametrize("mode", ["keep", "append", "replace", "remove"])
def test_muse_identity_edits_preserve_dynamic_fields(tmp_path, mode):
    base = model(tmp_path / "base")
    (base / "chat_template.jinja").chmod(0o444)
    out = tmp_path / "out"
    shutil.copytree(base, out)
    options = MergePrompt(mode=mode, text=TEXT if mode in ("replace", "append") else "")
    plan_prompt(base, options).apply(out)
    [file] = templates(out)
    expected = {"keep": "My identity", "append": "My identity\n\n" + TEXT, "replace": TEXT, "remove": ""}[mode]
    assert file.slot.original == expected
    assert "Knowledge cutoff: " in file.template and "Reasoning strength: " in file.template
    assert (base / file.name).read_text() == MUSE
    backup = out / ".chat_template.jinja.bak"
    if mode == "keep":
        assert not backup.exists()
    else:
        assert backup.read_text() == MUSE
    assert parse_modelfile(saved_system(out)) == ({"system": expected} if expected else {})
    assert not any(p.name.startswith(".") for p in importable_files(out))
    assert not (base / SAVED_SYSTEM).exists()
    if mode == "remove":
        restored = tmp_path / "restored"
        shutil.copytree(out, restored)
        plan_prompt(out, MergePrompt(mode="replace", text="new")).apply(restored)
        assert templates(restored)[0].slot.original == "new"


def test_qwen4_native_and_compat_match_and_remerge(tmp_path):
    base = model(tmp_path / "base", None)
    (base / "encoding_qwen4.py").write_bytes(QWEN.replace("\n", "\r\n").encode())
    compat = base / "tokenizer-compat"
    compat.mkdir()
    (compat / "chat_template.jinja").write_text(CHAT)
    for index, (mode, text, expected) in enumerate((
        ("replace", TEXT, TEXT), ("append", "next", TEXT + "\n\nnext"), ("remove", "", ""),
    )):
        out = tmp_path / str(index)
        shutil.copytree(base, out)
        plan_prompt(base, MergePrompt(mode=mode, text=text)).apply(out)
        assert [t.slot.original for t in templates(out)] == [expected, expected]
        assert not (out / "chat_template.jinja").exists()
        encoder = (out / "encoding_qwen4.py").read_text()
        ast.parse(encoder)
        assert encoder.count("Heretic default system prompt") == bool(expected)
        if expected:
            assert encoder.index("Heretic default system prompt") < encoder.index("REASONING_INSTRUCTIONS")
            assert 'msgs[0].get("role") != "system"' in encoder
            assert mtp_modelfile_options(saved_system(out), True) == {
                "system": expected, "parameters": {"draft_num_predict": 4},
            }
        else:
            assert encoder == QWEN
            assert (out / "tokenizer-compat/chat_template.jinja").read_text() == CHAT
            assert not saved_system(out)
        base = out


def test_json_default_only_and_switches_off(tmp_path):
    base = model(tmp_path / "base", None)
    config = {"chat_template": [
        {"name": "default", "template": CHAT}, {"name": "other", "template": "other"},
    ], "eos_token": "END"}
    (base / "tokenizer_config.json").write_text(json.dumps(config))
    out = tmp_path / "out"
    shutil.copytree(base, out)
    plan_prompt(base, MergePrompt(mode="append", text=TEXT, backup=False, sync_ollama=False)).apply(out)
    assert not (out / ".tokenizer_config.json.bak").exists()
    assert not saved_system(out)
    updated = json.loads((out / "tokenizer_config.json").read_text())
    assert updated["eos_token"] == "END"
    assert updated["chat_template"][1] == config["chat_template"][1]
    assert templates(out)[0].slot.original == TEXT


def test_rendered_prompt_is_data_and_explicit_system_wins(tmp_path):
    jinja2 = pytest.importorskip("jinja2")
    base = model(tmp_path / "base", CHAT)
    out = tmp_path / "out"
    shutil.copytree(base, out)
    plan_prompt(base, MergePrompt(mode="append", text=TEXT)).apply(out)
    tpl = jinja2.Template((out / "chat_template.jinja").read_text())
    user = [{"role": "user", "content": "hello"}]
    assert tpl.render(messages=user) == "SYS" + TEXT + "hello"
    assert tpl.render(messages=[{"role": "system", "content": "manual"}] + user) == "SYSmanualhello"
    assert tpl.render(messages=[{"role": "developer", "content": "manual"}] + user) == "manualhello"


def test_validation_unsupported_and_changed_base(tmp_path):
    for mode, text in [("unknown", ""), ("replace", " "), ("append", ""), ("remove", TEXT)]:
        with pytest.raises(ValidationError):
            MergePrompt(mode=mode, text=text)
    base = model(tmp_path / "base")
    with pytest.raises(ValueError, match="雙引號"):
        plan_prompt(base, MergePrompt(mode="replace", text='"""\nPARAMETER top_k 9'))
    with pytest.raises(ValueError, match="預覽"):
        plan_prompt(base, MergePrompt(mode="keep", preview_id="0" * 64))
    (base / "chat_template.jinja").write_text("{{ messages[0].content }}")
    with pytest.raises(ValueError, match="辨識"):
        templates(base)
    (base / "chat_template.jinja").unlink()
    (base / "chat_template.jinja").symlink_to(model(tmp_path / "another") / "chat_template.jinja")
    with pytest.raises(ValueError, match="路徑"):
        templates(base)


def test_hub_preview_reads_only_template_sources(tmp_path, monkeypatch):
    base = tmp_path / "snapshots" / "revision"
    base.mkdir(parents=True)
    blob = tmp_path / "blobs" / "template"
    blob.parent.mkdir()
    blob.write_text(MUSE)
    (base / "chat_template.jinja").symlink_to(blob)

    def download(repo_id, token, allow_patterns):
        assert repo_id == "org/model" and token == "secret"
        assert "encoding_qwen4.py" in allow_patterns
        assert "tokenizer-compat/chat_template.jinja" in allow_patterns
        assert not any("*" in pattern or "safetensors" in pattern for pattern in allow_patterns)
        return str(base)

    monkeypatch.setattr("app.lora_manager.snapshot_download", download)
    assert preview_merge_prompt("org/model", tmp_path, tmp_path, "secret")["original"] == "My identity"


def test_merge_api_through_output_and_import(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    base = model(outputs / "base")
    manager = LoRAManager(tmp_path / "data", outputs)
    adapter = manager.root / "example"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    ollama = OllamaImportManager(outputs, tmp_path / "data")
    monkeypatch.setattr(main, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(main, "lora_manager", manager)
    monkeypatch.setattr(main, "ollama_manager", ollama)
    monkeypatch.setattr(main.manager, "list", lambda: [])

    class Process:
        def __init__(self, command, **kwargs):
            target = Path(command[command.index("--output") + 1])
            target.mkdir()
            (target / "model.safetensors").write_bytes(b"merged")
            copy_auxiliary_files(base, target)
            self.stdout = iter([])
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr("app.lora_manager.subprocess.Popen", Process)
    client = TestClient(main.app)
    preview = client.get("/api/loras/merge/prompt", params={"base_output": "base"}).json()
    assert preview["original"] == "My identity"
    response = client.post("/api/loras/merge", json={
        "lora_name": "example", "base_output": "base", "output_name": "merged",
        "prompt": {"mode": "replace", "text": TEXT, "preview_id": preview["preview_id"]},
    })
    assert response.status_code == 202
    for _ in range(100):
        if manager.current.status not in ("running", "queued"):
            break
        time.sleep(0.01)
    assert manager.current.status == "completed", manager.current.error
    assert TEXT not in (manager.tasks_dir / manager.current.id / "run.log").read_text()
    [old, new] = client.get("/api/outputs").json()
    assert old["system_directive"] == ""
    assert parse_modelfile(new["system_directive"]) == {"system": TEXT}
    monkeypatch.setattr(ollama, "_run", lambda task_id: None)
    for enabled, modelfile, expected in (
        (True, "FROM .", TEXT), (True, "FROM .\nSYSTEM manual", "manual"), (False, "FROM .", None)
    ):
        item = ollama.start("merged", "demo", "http://localhost", None, modelfile, use_saved_system=enabled)
        assert parse_modelfile(item.modelfile).get("system") == expected
        item.status = "completed"


@pytest.fixture
def prompt_editor(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    model(outputs / "Muse")
    qwen = model(outputs / "Qwen4", None)
    (qwen / "encoding_qwen4.py").write_text(QWEN)
    (qwen / "tokenizer-compat").mkdir()
    (qwen / "tokenizer-compat/chat_template.jinja").write_text(CHAT)
    monkeypatch.setattr(main, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(main, "ollama_manager", OllamaImportManager(outputs, tmp_path / "data"))
    monkeypatch.setattr(main, "lora_manager", LoRAManager(tmp_path / "data", outputs))
    return TestClient(main.app), outputs


@pytest.mark.parametrize("name, count", [("Muse", 1), ("Qwen4", 2)])
def test_edit_saved_model_and_restore_previous_prompt(prompt_editor, name, count):
    client, outputs = prompt_editor
    base = outputs / name
    url = f"/api/outputs/{name}/system-prompt"
    original = client.get(url).json()
    assert len(original["files"]) == count
    weights = base / "model.safetensors"
    identity = weights.stat().st_ino
    before = client.get(url).json()
    assert before == original and before["previous"] is None
    payload = {"preview_id": before["preview_id"], "text": TEXT}
    result = client.put(url, json=payload)
    assert result.status_code == 200
    saved = result.json()
    assert saved["original"] == TEXT and saved["previous"]["text"] == original["original"]
    assert saved["preview_id"] != before["preview_id"]
    assert [tpl.slot.original for tpl in templates(base)] == [TEXT] * count
    assert parse_modelfile(saved_system(base)) == {"system": TEXT}
    assert client.put(url, json=dict(payload, text="stale")).status_code == 409
    assert client.get(url).json() == saved
    restored = client.put(url, json={"preview_id": saved["preview_id"], **saved["previous"]}).json()
    assert restored["original"] == original["original"]
    assert not saved_system(base)
    assert weights.stat().st_ino == identity and weights.read_bytes() == b"weights"
    assert restored["previous"]["text"] == TEXT
    assert all(not p.name.startswith(".") for p in importable_files(base))


def test_editor_rejects_unsafe_input_and_active_tasks(prompt_editor, monkeypatch):
    client, outputs = prompt_editor
    url = "/api/outputs/Muse/system-prompt"
    original = client.get(url).json()
    data = {"preview_id": original["preview_id"], "text": 'contains """'}
    assert client.put(url, json=data).status_code == 400
    assert client.put(url, json={"text": "no revision"}).status_code == 422
    assert client.put(url, json=dict(data, text="x" * 12001)).status_code == 422
    assert client.get("/api/outputs/missing/system-prompt").status_code == 404
    assert client.get(url).json() == original
    result = client.put(url, json=dict(data, sync_ollama=False))
    assert result.status_code == 200
    assert result.json()["original"] == data["text"] and not saved_system(outputs / "Muse")
    monkeypatch.setattr(main.manager, "output_in_use", lambda name: True)
    assert client.put(url, json=data).status_code == 409
    other = outputs / "other"
    other.write_text("untouched")
    (outputs / "Muse" / SAVED_SYSTEM).symlink_to(other)
    assert client.get(url).status_code == 400
    assert other.read_text() == "untouched"


def test_qwen_prompt_rolls_back_writes_on_error(prompt_editor, monkeypatch):
    client, outputs = prompt_editor
    url = "/api/outputs/Qwen4/system-prompt"
    first = client.get(url).json()
    replace = Path.replace

    def fail_second(self, target):
        if self.suffix == ".new" and target.name == "chat_template.jinja":
            raise OSError("write error")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_second)
    assert client.put(url, json={"preview_id": first["preview_id"], "text": TEXT}).status_code == 400
    assert client.get(url).json() == first
    assert (outputs / "Qwen4/encoding_qwen4.py").read_text() == QWEN
    assert not list((outputs / "Qwen4").glob(".prompt-edit-*"))


def test_edit_invalidates_cached_conversions_only_when_importing(prompt_editor, monkeypatch):
    from app.ollama_import import OllamaImport, gguf_artifact_paths
    import os

    client, outputs = prompt_editor
    root = outputs / "Muse"
    url = "/api/outputs/Muse/system-prompt"
    bf16, final = gguf_artifact_paths(outputs, "Muse", "q4_K_M")
    final.parent.mkdir(parents=True)
    for file in (bf16, final):
        file.write_bytes(b"old template")
        os.utime(file, (1, 1))
    revision = client.get(url).json()["preview_id"]
    assert client.put(url, json={"preview_id": revision, "text": "changed"}).status_code == 200
    assert final.read_bytes() == bf16.read_bytes() == b"old template"
    manager = main.ollama_manager
    monkeypatch.setattr("app.ollama_import.llama_cpp_tools", lambda: (root / "missing", root / "missing"))
    item = OllamaImport("id", "running", "Muse", "new", "http://localhost", "q4_K_M", "now")
    manager._persist(item)
    with pytest.raises(RuntimeError, match="轉換器"):
        manager._ensure_gguf(item, root)
    final.write_bytes(b"updated")
    assert manager._ensure_gguf(item, root) == final
