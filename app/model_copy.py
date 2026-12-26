# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent copies of complete outputs and locally mounted Ollama GGUF models."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import struct
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .merge_prompt import PromptChanged, PromptEdit
from .ollama_import import INDEPENDENT_COPY_MARKER, OllamaClient, complete_safetensors_directory, format_bytes
from .ollama_models import canonical_model_name
from .ollama_warm import (
    DIGEST_PATTERN, MANIFEST_ROOTS, MAX_MANIFEST_BYTES, _find_file,
    blob_path, manifest_parts, read_gguf_tables,
)

CHUNK = 8 * 1024 * 1024
MODEL = "application/vnd.ollama.image.model"
PROJECTOR = "application/vnd.ollama.image.projector"
NESTED = "application/vnd.docker.distribution.manifest.v2+json"


def copy_key(name: str) -> str:
    return canonical_model_name(name.lower().removeprefix("ollama.com/"))


@dataclass
class CopyJob:
    kind: str
    name: str
    new_name: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "running"
    phase: str = "checking"
    done: int = 0
    total: int = 0
    error: str = ""


class ModelCopies:
    """One worker. The lock only protects reservations, cancellation and publication."""

    def __init__(self):
        self.lock = threading.RLock()
        self.current: CopyJob | None = None

    def active(self, kind: str | None = None) -> CopyJob | None:
        item = self.current
        if item and item.status in ("running", "cancelling") and (not kind or item.kind == kind):
            return item
        return None

    def start(self, job: CopyJob, work) -> dict:
        with self.lock:
            if self.active():
                raise RuntimeError("已有模型正在複製，請等候完成")
            self.current = job
            threading.Thread(target=self._run, args=(job, work), daemon=True).start()
            return asdict(job)

    def _run(self, job, work):
        try:
            work(job)
            with self.lock:
                job.status = "completed"
        except Exception as exc:
            with self.lock:
                if job.status == "cancelling":
                    job.status = "cancelled"
                else:
                    job.error = str(getattr(exc, "detail", None) or exc)
                    job.status = "failed"

    def cancel(self, task_id: str) -> dict:
        with self.lock:
            job = self.active()
            if not job or job.id != task_id or job.phase in ("uploading", "creating", "verifying", "publishing"):
                raise ValueError("任務已結束或已開始寫入 Ollama，無法取消")
            job.status = "cancelling"
            return asdict(job)

    def begin_writing(self, job: CopyJob, phase: str):
        with self.lock:
            check_cancel(job)
            job.phase = phase


def check_cancel(job: CopyJob):
    if job.status == "cancelling":
        raise InterruptedError("已取消")


def require_space(root: Path, size: int):
    free = shutil.disk_usage(root).free
    if free < size:
        raise RuntimeError(f"磁碟空間不足，需要 {format_bytes(size)}，可用 {format_bytes(free)}")


def local_files(source: Path) -> dict[Path, os.stat_result]:
    """No links, device files, caches, or weight references outside the output."""
    files = {}
    for current, directories, names in os.walk(source, onerror=_raise_os_error):
        directories[:] = [d for d in directories if d not in (".cache", ".git", "__pycache__")]
        for name in directories + names:
            path = Path(current) / name
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"模型含有符號連結或特殊檔案，無法建立獨立副本（{name}）")
            files[path.relative_to(source)] = info
    index = Path("model.safetensors.index.json")
    if index in files:
        weights = json.loads((source / index).read_bytes())["weight_map"]
        if not weights or any(Path(name) not in files for name in weights.values()):
            raise ValueError("模型分片不完整或指向模型資料夾外")
    elif Path("model.safetensors") not in files:
        raise ValueError("找不到完整的模型權重")
    return files


def _raise_os_error(exc):
    raise exc


def copy_output(job: CopyJob, root: Path, publish):
    source = root / job.name
    files = local_files(source)
    job.total = sum(info.st_size for info in files.values())
    require_space(root, job.total)
    job.phase = "copying"
    # Nest the partial model so even a complete index cannot enter /api/outputs.
    with tempfile.TemporaryDirectory(dir=root, prefix=".model-copy-") as tmp:
        staged = Path(tmp) / "model"
        for relative, info in files.items():
            check_cancel(job)
            original, target = source / relative, staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            # Explicit reads and writes: neither hard links nor copy-on-write clones.
            with original.open("rb") as src, target.open("xb") as dst:
                if not os.path.samestat(info, os.fstat(src.fileno())):
                    raise RuntimeError(f"來源檔案已變更（{relative}）")
                while chunk := src.read(CHUNK):
                    check_cancel(job)
                    dst.write(chunk)
                    job.done += len(chunk)
                dst.flush()
                os.fsync(dst.fileno())
                if dst.tell() != info.st_size or os.path.samestat(info, os.fstat(dst.fileno())):
                    raise RuntimeError(f"無法確認獨立副本（{relative}）")
            shutil.copystat(original, target)
        after = local_files(source)
        if (files.keys() != after.keys() or any(
            not os.path.samestat(info, after[path]) or info.st_mtime_ns != after[path].st_mtime_ns
            or info.st_size != after[path].st_size for path, info in files.items()
        )):
            raise RuntimeError("複製期間來源模型已變更")
        if not complete_safetensors_directory(staged):
            raise RuntimeError("副本缺少權重分片")
        # A future import must give even a byte-identical conversion its own
        # Ollama weights. The marker contains no path back to the source.
        (staged / INDEPENDENT_COPY_MARKER).touch(exist_ok=True)
        publish(job, staged)


def _manifest(root: Path, name: str, digest: str) -> dict:
    parts = manifest_parts(name)
    if not parts:
        raise ValueError("不支援此 Ollama 模型路徑")
    hosts, namespace, model, tag = parts
    for folder in MANIFEST_ROOTS:
        for host in hosts:
            path = _find_file(root / folder, (host, namespace, model, tag))
            if path and path.resolve().is_relative_to(root.resolve()) and path.stat().st_size <= MAX_MANIFEST_BYTES:
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() == digest.removeprefix("sha256:"):
                    return json.loads(raw)
    raise ValueError("Ollama 清單與本機掛載的模型目錄不符，無法確認獨立權重")


def _blob(root: Path, layer: dict) -> Path:
    match = DIGEST_PATTERN.fullmatch(layer["digest"])
    if not match:
        raise ValueError("Ollama 權重識別碼無效")
    path = blob_path(str(root), match[1])
    if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve())
            or path.stat().st_size != layer["size"]):
        raise ValueError("Ollama 模型檔案缺少或大小不符")
    return path


def _read_text(root: Path, layer: dict) -> str:
    if layer["size"] > 16 * 1024**2:
        raise ValueError("Ollama 模型的設定檔過大")
    data = _blob(root, layer).read_bytes()
    if "sha256:" + hashlib.sha256(data).hexdigest() != layer["digest"]:
        raise ValueError("Ollama 模型設定與清單不符")
    return data.decode("utf-8")


def ollama_layers(root: Path, manifest: dict) -> tuple[dict, dict]:
    config = json.loads(_read_text(root, manifest["config"]))
    if config.get("model_format") != "gguf":
        raise ValueError("目前 Ollama 獨立複製支援本機 GGUF 模型")
    options = {k: config[k] for k in ("renderer", "parser", "requires") if config.get(k)}
    weights = {}
    for layer in manifest["layers"]:
        media = layer["mediaType"]
        if media in (MODEL, PROJECTOR):
            if media in weights:
                raise ValueError("不支援多份主模型或多份視覺權重")
            weights[media] = layer
        elif media == NESTED:
            # Some official models also record the parent manifest. Only
            # provenance may be omitted, never a separate embedded model.
            parent = json.loads(_read_text(root, layer))
            if not all(item in manifest["layers"] for item in parent["layers"]):
                raise ValueError("此模型含有額外子模型，無法保證權重獨立")
        elif media == "application/vnd.ollama.image.license":
            options.setdefault("license", []).append(_read_text(root, layer))
        elif media in ("application/vnd.ollama.image.system", "application/vnd.ollama.image.template"):
            options[media.rsplit(".", 1)[-1]] = _read_text(root, layer)
        elif media in ("application/vnd.ollama.image.params", "application/vnd.ollama.image.messages"):
            key = "parameters" if media.endswith("params") else "messages"
            options[key] = json.loads(_read_text(root, layer))
        else:
            raise ValueError(f"無法獨立複製這種 Ollama 模型層（{media}）")
    if MODEL not in weights:
        raise ValueError("模型缺少 GGUF 主權重")
    return weights, options


def gguf_prefix(path: Path) -> bytes:
    """Give this blob its own identity without changing a single tensor byte.

    GGUF data offsets are relative to the aligned tensor data section. Grow the
    KV table by a multiple of that alignment so the entire remainder, including
    padding, can be streamed verbatim. A new key is safe even on a copy of a copy.
    """
    info = read_gguf_tables(path)
    if not info["tensor_count"]:
        raise ValueError("GGUF 缺少張量")
    with path.open("rb") as stream:
        header = stream.read(24)
    count, = struct.unpack_from("<Q", header, 16)
    alignment = info["alignment"]
    key = b"heretic.copy." + uuid.uuid4().hex.encode("ascii")
    # A GGUF string key and a UINT32 value occupy len(key) + 16 bytes.
    key += b"_" * (-(len(key) + 16) % alignment)
    if len(key) > 65535:
        raise ValueError("GGUF 對齊值過大，無法安全建立副本")
    return header[:16] + struct.pack("<QQ", count + 1, len(key)) + key + struct.pack("<II", 4, 1)


def _digest(job: CopyJob, path: Path, prefix: bytes, expected: str) -> str:
    new = hashlib.sha256(prefix)
    with path.open("rb") as stream:
        old = hashlib.sha256(stream.read(24))
        job.done += 24
        while chunk := stream.read(CHUNK):
            check_cancel(job)
            old.update(chunk)
            new.update(chunk)
            job.done += len(chunk)
    if "sha256:" + old.hexdigest() != expected:
        raise ValueError("原始 Ollama 權重與清單不符，停止複製")
    return "sha256:" + new.hexdigest()


def gguf_chunks(path: Path, prefix: bytes):
    with path.open("rb") as stream:
        stream.seek(24)
        yield prefix
        yield from iter(lambda: stream.read(CHUNK), b"")


def check_tags(client: OllamaClient, new_name: str, source_name: str | None = None) -> str | None:
    """Refuse overwrites, including default tags and alternate names for the same model."""
    source = None
    for entry in client.tags()["models"]:
        name = entry.get("name") or entry.get("model")
        if name == source_name:
            source = entry["digest"]
        if copy_key(name) == copy_key(new_name):
            raise ValueError("Ollama 已有同名模型，請換一個名稱")
    if source_name and not source:
        raise ValueError("Ollama 找不到指定的來源模型")
    return source


def ollama_prompt(root: Path, name: str, digest: str) -> dict:
    # Use the exact manifest from the list. The details panel truncates long
    # prompts and may include text implied by a renderer instead of SYSTEM.
    _, options = ollama_layers(root, _manifest(root, name, digest))
    return {"original": options.get("system", ""), "preview_id": digest.removeprefix("sha256:")}


def copy_ollama(job: CopyJob, root: Path, client: OllamaClient, copies: ModelCopies,
                prompt: PromptEdit | None = None):
    source = check_tags(client, job.new_name, job.name)
    if prompt and prompt.preview_id != source.removeprefix("sha256:"):
        raise PromptChanged("Ollama 模型已變更，請重新整理後再編輯")
    weights, options = ollama_layers(root, _manifest(root, job.name, source))
    if prompt:
        if prompt.text:
            options["system"] = prompt.text
        else:
            options.pop("system", None)
    job.phase = "hashing"
    uploads = {}
    for media, layer in weights.items():
        path = _blob(root, layer)
        prefix = gguf_prefix(path)
        size = layer["size"] + len(prefix) - 24
        job.total += layer["size"] + size
        uploads[media] = (path, prefix, size)
    require_space(root, sum(size for _, _, size in uploads.values()))
    digests = {}
    for media, (path, prefix, _) in uploads.items():
        digest = _digest(job, path, prefix, weights[media]["digest"])
        if digest in digests.values() or client.blob_exists(digest):
            raise RuntimeError("無法建立全新的獨立權重，請重試")
        digests[media] = digest
    if check_tags(client, job.new_name, job.name) != source:
        raise RuntimeError("來源模型已變更")
    copies.begin_writing(job, "uploading")
    files = {}
    for media, (path, prefix, size) in uploads.items():
        start = job.done
        name = "model.gguf" if media == MODEL else "mmproj.gguf"
        client.upload_chunks(name, size, digests[media], gguf_chunks(path, prefix),
                             lambda done, total: setattr(job, "done", start + done))
        files[name] = digests[media]
    if check_tags(client, job.new_name, job.name) != source:
        raise RuntimeError("來源模型已變更，已停止建立副本")
    job.phase = "creating"
    if client.create(job.new_name, files, None, options).get("status") != "success":
        raise RuntimeError("Ollama 未確認建立成功，請重新整理清單")
    job.phase = "verifying"
    entries = client.tags()["models"]
    target = next((item for item in entries if copy_key(item["name"]) == copy_key(job.new_name)), None)
    if not target or not any(item["name"] == job.name and item["digest"] == source for item in entries):
        raise RuntimeError("無法確認新舊模型清單，請重新整理檢查")
    copied, copied_options = ollama_layers(root, _manifest(root, target["name"], target["digest"]))
    if prompt and copied_options.get("system", "") != prompt.text:
        raise RuntimeError("無法確認新模型的 SYSTEM，請檢查 Ollama 模型詳細資料")
    if {k: v["digest"] for k, v in copied.items()} != digests:
        raise RuntimeError("新模型清單的獨立權重驗證失敗，請檢查新模型")
    for media, layer in copied.items():
        path = _blob(root, layer)
        if path.stat().st_nlink != 1 or any(path.samefile(item[0]) for item in uploads.values()):
            raise RuntimeError("無法確認複製的模型檔案已獨立")
