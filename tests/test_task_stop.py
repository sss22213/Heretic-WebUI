import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import main
from app.lora_manager import LoRAManager, LoRATask
from app.ollama_import import OllamaImportManager, OllamaImport


def test_merge_cancel_reaps_only_the_requested_job(tmp_path, monkeypatch):
    manager = LoRAManager(tmp_path)
    monkeypatch.setattr(main, "lora_manager", manager)
    task = LoRATask(
        id="abcd",
        operation="merge",
        status="queued",
        created_at="",
        lora_name="adapter",
        output_name="merged",
    )
    manager.current = task
    started = threading.Event()
    proc = []
    popen = subprocess.Popen

    def slow(command, **kw):
        child = popen([sys.executable, "-c", "import time; time.sleep(30)"], **kw)
        proc.append(child)
        started.set()
        return child

    monkeypatch.setattr(subprocess, "Popen", slow)
    worker = threading.Thread(
        target=manager._merge, args=(task.id, tmp_path, tmp_path, tmp_path)
    )
    worker.start()
    assert started.wait(5)
    with pytest.raises(HTTPException):
        main.stop_merge("previous")
    assert proc[0].poll() is None
    assert main.stop_merge(task.id)["requested"]
    worker.join(10)
    assert not worker.is_alive() and proc[0].poll() is not None
    assert task.status == "cancelled" and not (tmp_path / "merged").exists()


def test_import_stop_prevents_create(tmp_path, monkeypatch):
    manager = OllamaImportManager(tmp_path, tmp_path)
    monkeypatch.setattr(main, "ollama_manager", manager)
    item = OllamaImport(
        id="1234",
        status="queued",
        output_name="model",
        model_name="demo",
        base_url="http://test",
        quantize=None,
        created_at="",
    )
    manager.current = item
    monkeypatch.setattr(
        "app.ollama_import.OllamaClient.version", lambda self: dict(version="1.0.0")
    )
    monkeypatch.setattr("app.ollama_import.importable_files", lambda directory: [])
    monkeypatch.setattr(
        "app.ollama_import.ollama_compatibility_error", lambda *args: None
    )

    def upload(*args):
        manager._set_phase(item, "uploading")
        assert main.stop_import("1234")["requested"]
        return {}

    monkeypatch.setattr(manager, "_upload_files", upload)
    manager._run("1234")
    assert item.status == "cancelled", item.error
    manager.current = SimpleNamespace(id="56", phase="creating", status="running")
    with pytest.raises(HTTPException):
        main.stop_import("56")
