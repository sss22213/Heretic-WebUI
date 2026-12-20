# SPDX-License-Identifier: AGPL-3.0-or-later
"""Upload a stored model to Hugging Face.

Two kinds of source: an output folder (a merged model or an adapter, as
Safetensors with what a model needs next to its weights) and GGUF files that
the Ollama import keeps in outputs/.gguf/<name>/. Only allow-listed files are
sent; hidden files, caches, checkpoints, pickles and whatever else is not part
of a model never are, and no local file is ever written, moved or deleted.

The upload runs in a child process (`python -u -m app.hf_upload --spec ...`):
it can be cancelled with a signal to its process group, and it starts with the
WebUI's environment as it is at that moment, which carries HTTPS_PROXY while
the transfer limiter is on, so the upload cap applies to it. The token reaches
the child through HF_TOKEN in its environment only; the spec file, the command
line, the task record and the log never hold it, and every line the child
prints is scrubbed of it before it is logged.

The child uploads with HfApi.upload_folder. In huggingface_hub 2.x (the image
has 2.7.0, which no longer has upload_large_folder) upload_folder with hf_xet
installed is the streamed, resumable pipeline: it writes nothing into the
folder it reads, uploads through Xet with chunk de-duplication, skips files
the repo already has unchanged and commits in batches. The child feeds it a
staging view (symlinks to the allowed files, plus a generated README.md if
one is chosen) under the WebUI data directory, one folder per commit: the
weights in parts of about GROUP_TARGET_BYTES, then the small files (config,
tokenizer, card) last, so a cancel or a failure keeps every part already
committed and the repo only gets its config and card once the weights are in.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from .ollama_import import (
    GGUF_OUTPUT_DIR_NAME,
    HF_REPO_ID,
    complete_safetensors_directory,
    format_bytes,
    gguf_kind_from_name,
    record_recency,
)

HUB_URL = "https://huggingface.co"
# Lines the child prints with this prefix are events (JSON); any other line is
# log text (library warnings, a traceback).
EVENT_PREFIX = "HFUPLOAD "
LOG_TAIL_BYTES = 32 * 1024
LOG_LINE_LIMIT = 2000
# The weights go up in parts of about this size, one commit each: what a
# cancel or a broken connection can cost at most, while a model of a hundred
# gigabytes still needs only about ten commits.
GROUP_TARGET_BYTES = 10 * 1000**3
CARD_TEXT_LIMIT = 64 * 1024
LIST_LIMIT = 200
# Hugging Face's repository limits (docs/hub/storage-limits, 2026): files are
# recommended below 200 GB and refused from 500 GB; a free account has 100 GB
# of private storage.
RECOMMENDED_FILE_BYTES = 200 * 1000**3
MAX_FILE_BYTES = 500 * 1000**3
FREE_PRIVATE_STORAGE_BYTES = 100 * 1000**3
WHOAMI_CACHE_SECONDS = 300
CANCEL_TIMEOUT_SECONDS = 20
PERSIST_INTERVAL_SECONDS = 2.0

PHASES = ("queued", "preparing", "uploading", "committing", "deleting", "completed", "failed", "cancelled")

# Python files a repo ships for trust_remote_code are named by an auto_map in
# one of these.
AUTO_MAP_FILES = ("config.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json")
TOKENIZER_NAMES = frozenset(
    {
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "tekken.json",
    }
)
TEMPLATE_NAMES = frozenset({"chat_template.json"})
LICENSE_NAME = re.compile(r"^(?:licen[cs]e|notice|use_policy)(?:[._-][\w.-]*)?$", re.IGNORECASE)
EXCLUDED_DIRECTORY = re.compile(r"^(?:__pycache__|checkpoints?|checkpoint[-_].*|runs|logs|wandb)$", re.IGNORECASE)
FORBIDDEN_SUFFIXES = {
    ".bin": "pickle 格式的權重（只上傳 Safetensors）",
    ".pt": "pickle 格式的權重（只上傳 Safetensors）",
    ".pth": "pickle 格式的權重（只上傳 Safetensors）",
    ".ckpt": "訓練檢查點",
    ".pkl": "pickle 檔",
    ".pickle": "pickle 檔",
    ".onnx": "其他格式的權重",
    ".h5": "其他格式的權重",
    ".msgpack": "其他格式的權重",
    ".gguf": "GGUF 檔（請改用 GGUF 上傳，放到另一個 repo）",
    ".partial": "未完成的暫存檔",
    ".tmp": "暫存檔",
    ".lock": "鎖定檔",
    ".incomplete": "未完成的下載",
}
RELATIVE_IMPORTS = (
    re.compile(r"^\s*import\s+\.(\S+)\s*$", re.MULTILINE),
    re.compile(r"^\s*from\s+\.(\S+)\s+import", re.MULTILINE),
)
HF_TOKEN_LIKE = re.compile(r"hf_[A-Za-z0-9]{16,}")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
REPO_SEGMENT = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
# A model in the Hugging Face cache: .../models--org--name/snapshots/<sha>.
CACHE_SNAPSHOT = re.compile(r"models--([\w.-]+?)--([\w.-]+)(?:/|$)")
GGUF_WEBUI_NAME = re.compile(
    r"^(?P<stem>.+?)(?P<mtp>-MTP)?-(?P<type>BF16|F16|F32|Q\d[A-Z0-9_]*|IQ\d[A-Z0-9_]*)\.gguf$",
    re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def scrub(text: str, token: str | None = None) -> str:
    """text without the token (and without anything shaped like a HF token)."""
    if token:
        text = text.replace(token, "***")
    return HF_TOKEN_LIKE.sub("hf_***", text)


def decimal_size(value: int) -> str:
    """Sizes the way the Hub shows them (1 GB = 10^9 bytes)."""
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1000
    return f"{value} B"


class HFUploadError(Exception):
    """A refusal or failure with its HTTP status, a stable code and a zh-TW message."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


# ---------------------------------------------------------------- requests


class HFUploadRequest(BaseModel):
    source: Literal["output", "gguf"]
    output_name: str = Field(min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9._-]+$")
    gguf_files: list[str] = Field(default_factory=list, max_length=64)
    repo_id: str = Field(min_length=3, max_length=96)
    # The visibility of a repository this upload creates; an existing one
    # keeps its own. Public has to be asked for.
    private: bool = True
    model_card: Literal["auto", "folder", "generated", "none"] = "auto"
    # base_model of a generated card: None takes the server's suggestion, ""
    # leaves it out.
    card_base_model: str | None = Field(default=None, max_length=96)
    delete_remote_extras: bool = False
    hf_token: str | None = Field(default=None, max_length=2048, exclude=True, repr=False)

    @field_validator("repo_id", "card_base_model", "hf_token")
    @classmethod
    def normalize_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if any(ord(char) < 32 for char in value):
            raise ValueError("不可包含控制字元")
        return value

    @field_validator("hf_token")
    @classmethod
    def blank_token_is_none(cls, value: str | None) -> str | None:
        return value or None

    @field_validator("card_base_model")
    @classmethod
    def hub_model_id(cls, value: str | None) -> str | None:
        if value and (not HF_REPO_ID.fullmatch(value) or local_reference(value)):
            raise ValueError("模型卡的 base_model 必須是 Hugging Face 模型 ID（org/name）")
        return value

    @field_validator("gguf_files")
    @classmethod
    def plain_paths(cls, value: list[str]) -> list[str]:
        cleaned = []
        for path in value:
            path = path.strip()
            if not path or len(path) > 1000 or any(ord(char) < 32 for char in path):
                raise ValueError("GGUF 路徑不可為空、超過 1000 字元或包含控制字元")
            if path not in cleaned:
                cleaned.append(path)
        return cleaned


class HFUploadStartRequest(HFUploadRequest):
    plan_digest: str = Field(pattern=r"^[0-9a-f]{64}$")


def repo_id_error(repo_id: str) -> str | None:
    """Why repo_id is not a Hugging Face model repository ID, if it is not."""
    parts = repo_id.split("/")
    if len(parts) != 2:
        return "Repo ID 格式應為 namespace/name（例如 your-name/model-name）"
    if len(repo_id) > 96:
        return "Repo ID 最長 96 個字元"
    for part in parts:
        if not REPO_SEGMENT.fullmatch(part):
            return "Repo ID 的每一段只能用英數字、點、底線與連字號，且必須以英數字開頭與結尾"
        if "--" in part or ".." in part:
            return "Repo ID 不可包含「--」或「..」"
    if parts[1].lower().endswith(".git"):
        return "Repo 名稱不可以 .git 結尾"
    return None


def local_reference(value: str) -> bool:
    """Whether a base_model value is a local path rather than a Hub ID."""
    return (
        value.startswith(("/", ".", "~"))
        or "\\" in value
        or value.count("/") > 1
        or ":" in value
    )


# ---------------------------------------------------------------- local files


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def custom_code_files(root: Path) -> set[str]:
    """The Python files trust_remote_code needs: auto_map's modules and their relative imports."""
    pending: list[str] = []
    for name in AUTO_MAP_FILES:
        auto_map = _read_json(root / name).get("auto_map")
        values = auto_map.values() if isinstance(auto_map, dict) else [auto_map]
        for value in values:
            for reference in value if isinstance(value, (list, tuple)) else [value]:
                # "repo--module.Class" lives in another repository.
                if not isinstance(reference, str) or "--" in reference or "." not in reference:
                    continue
                pending.append(reference.rsplit(".", 1)[0].replace(".", "/") + ".py")
    found: set[str] = set()
    while pending:
        relative = pending.pop()
        if relative in found:
            continue
        parts = PurePosixPath(relative).parts
        if not parts or any(part in ("", ".", "..") or part.startswith(".") for part in parts):
            continue
        path = root.joinpath(*parts)
        if not _regular_file(path):
            continue
        found.add(relative)
        try:
            with path.open("rb") as handle:
                content = handle.read(1024 * 1024).decode("utf-8", errors="replace")
        except OSError:
            continue
        parent = PurePosixPath(relative).parent
        for pattern in RELATIVE_IMPORTS:
            for module in pattern.findall(content):
                module = module.strip().rstrip(",")
                if module and re.fullmatch(r"[\w.]+", module):
                    pending.append((parent / (module.replace(".", "/") + ".py")).as_posix())
    return found


def classify_file(relative: PurePosixPath, code_files: set[str]) -> tuple[str | None, str | None]:
    """(kind, None) for a file an output upload sends, else (None, why not)."""
    name = relative.name
    lower = name.lower()
    suffix = relative.suffix.lower()
    if relative.as_posix() == "README.md":
        return "card", None
    if lower.endswith(".safetensors.index.json"):
        return "index", None
    if suffix == ".safetensors":
        return "weights", None
    if name in TOKENIZER_NAMES or suffix in (".model", ".tiktoken"):
        return "tokenizer", None
    if lower.endswith("config.json"):
        return "config", None
    if name in TEMPLATE_NAMES or suffix == ".jinja":
        return "template", None
    if suffix == ".py":
        if relative.as_posix() in code_files:
            return "code", None
        return None, "沒有被 auto_map 引用的 Python 檔"
    if LICENSE_NAME.match(name):
        return "license", None
    if suffix in FORBIDDEN_SUFFIXES:
        return None, FORBIDDEN_SUFFIXES[suffix]
    if lower == "readme.md":
        return None, "子資料夾的 README"
    return None, "不在允許上傳的檔案類型內"


def _walk(root: Path, skipped: list[dict]):
    """(relative path, absolute path, stat) of the plain files under root.

    Hidden folders and files, symlinks and checkpoint/log/cache folders are
    left out and noted in skipped; nothing below them is looked at.
    """
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        relative_dir = PurePosixPath(Path(current).relative_to(root).as_posix())
        kept = []
        for name in sorted(dirnames):
            relative = (relative_dir / name).as_posix()
            if name.startswith("."):
                skipped.append({"path": relative + "/", "reason": "隱藏資料夾（快取或暫存）"})
            elif os.path.islink(os.path.join(current, name)):
                skipped.append({"path": relative + "/", "reason": "符號連結"})
            elif EXCLUDED_DIRECTORY.match(name):
                skipped.append({"path": relative + "/", "reason": "訓練檢查點、紀錄或快取資料夾"})
            else:
                kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            relative = relative_dir / name
            path = Path(current) / name
            if name.startswith("."):
                skipped.append({"path": relative.as_posix(), "reason": "隱藏檔"})
                continue
            try:
                info = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISLNK(info.st_mode):
                skipped.append({"path": relative.as_posix(), "reason": "符號連結"})
            elif not stat.S_ISREG(info.st_mode):
                skipped.append({"path": relative.as_posix(), "reason": "不是一般檔案"})
            else:
                yield PurePosixPath(*relative.parts), path, info


def scan_output(root: Path) -> tuple[list[dict], list[dict]]:
    """The files an upload of an output folder sends, and what it leaves out."""
    code_files = custom_code_files(root)
    files: list[dict] = []
    skipped: list[dict] = []
    for relative, path, info in _walk(root, skipped):
        kind, reason = classify_file(relative, code_files)
        if kind is None:
            skipped.append({"path": relative.as_posix(), "reason": reason})
            continue
        files.append(
            {
                "path": relative.as_posix(),
                "size": info.st_size,
                "kind": kind,
                "source": str(path),
                "mtime_ns": info.st_mtime_ns,
            }
        )
    files.sort(key=lambda item: item["path"])
    skipped.sort(key=lambda item: item["path"])
    return files, skipped


def scan_gguf(folder: Path) -> list[dict]:
    """The GGUF files in outputs/.gguf/<name>/ (no hidden folders, no partial files)."""
    found = []
    for relative, path, info in _walk(folder, []):
        if relative.suffix.lower() == ".gguf" and info.st_size > 0:
            found.append(
                {
                    "path": relative.as_posix(),
                    "size": info.st_size,
                    "kind": gguf_kind_from_name(relative.as_posix()),
                    "source": str(path),
                    "mtime_ns": info.st_mtime_ns,
                }
            )
    return sorted(found, key=lambda item: item["path"])


def output_type(directory: Path) -> str | None:
    """"model" for a complete merged model, "adapter" for a Safetensors adapter, else None."""
    if not directory.is_dir() or directory.is_symlink():
        return None
    if complete_safetensors_directory(directory):
        return "model"
    if (directory / "adapter_config.json").is_file() and any(directory.glob("adapter_model*.safetensors")):
        return "adapter"
    return None


def front_matter(text: str) -> dict | None:
    """The YAML front matter of a model card as a dict, None without (or with broken) one."""
    match = re.match(r"---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)", text, re.DOTALL)
    if not match:
        return None
    try:
        value = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return None
    return value if isinstance(value, dict) else None


def card_base_models(metadata: dict | None) -> list[str]:
    value = (metadata or {}).get("base_model")
    values = value if isinstance(value, list) else [value]
    return [item.strip() for item in values if isinstance(item, str) and item.strip()]


def hub_id_from_reference(reference: str | None) -> str | None:
    """A Hub model ID from a recorded base: an ID itself, or a Hugging Face cache path."""
    if not reference:
        return None
    reference = reference.strip()
    if HF_REPO_ID.fullmatch(reference) and not local_reference(reference):
        return reference
    match = CACHE_SNAPSHOT.search(reference)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    return None


# ---------------------------------------------------------------- provenance


def output_provenance(records_dir: Path, output_name: str) -> dict | None:
    """How the WebUI made an output, from its job and LoRA merge records (newest wins, see record_recency)."""
    found: list[tuple[tuple[str, str], dict]] = []
    for path in records_dir.glob("jobs/*/job.json"):
        record = _read_json(path)
        if record.get("status") != "completed":
            continue
        if Path(str(record.get("output_directory") or "")).name != output_name:
            continue
        request = record.get("request") if isinstance(record.get("request"), dict) else {}
        if record.get("heretic_channel") == "ara":
            modifier = "ARA"
        else:
            modifier = {"abliteration": "Abliteration", "ara": "ARA"}.get(
                str(request.get("modifier") or "abliteration"), "Abliteration"
            )
        found.append(
            (
                record_recency(record),
                {
                    "kind": "heretic",
                    "base": request.get("model") if isinstance(request.get("model"), str) else None,
                    "export": request.get("export_strategy") or "merge",
                    "modifier": modifier,
                },
            )
        )
    for path in records_dir.glob("lora_tasks/*/task.json"):
        record = _read_json(path)
        if (
            record.get("status") == "completed"
            and record.get("operation") == "merge"
            and record.get("output_name") == output_name
        ):
            found.append(
                (
                    record_recency(record),
                    {
                        "kind": "merge",
                        "base": record.get("base_model") if isinstance(record.get("base_model"), str) else None,
                        "lora": record.get("lora_name"),
                        "lora_alpha": record.get("lora_alpha"),
                    },
                )
            )
    if not found:
        return None
    return max(found, key=lambda item: item[0])[1]


# ---------------------------------------------------------------- model cards


def _base_link(base: str | None) -> str:
    hub = hub_id_from_reference(base)
    if hub:
        return f"[{hub}]({HUB_URL}/{hub})"
    if base and "/" not in base:
        return f"the local model `{base}`"
    return "a local model"


def _provenance_sentence(name: str, provenance: dict | None) -> str | None:
    if not provenance:
        return None
    base = _base_link(provenance.get("base"))
    if provenance["kind"] == "heretic":
        if provenance.get("export") == "adapter":
            return (
                f"`{name}` is a LoRA adapter for {base}, made with "
                f"[Heretic](https://github.com/p-e-w/heretic) ({provenance['modifier']} modifier)."
            )
        return (
            f"`{name}` was made from {base} with "
            f"[Heretic](https://github.com/p-e-w/heretic) ({provenance['modifier']} modifier) "
            "and saved as a merged model."
        )
    alpha = provenance.get("lora_alpha")
    alpha_text = f" with lora_alpha {alpha:g}" if isinstance(alpha, (int, float)) else ""
    lora = provenance.get("lora")
    lora_text = f"the LoRA adapter `{lora}`" if isinstance(lora, str) and lora else "a LoRA adapter"
    return f"`{name}` was made by merging {lora_text} into {base}{alpha_text}."


def _gguf_type(path: str, output_name: str) -> tuple[str, bool]:
    """(what a GGUF file is, whether its name is the WebUI conversion's)."""
    base = path.rsplit("/", 1)[-1]
    for float_type in ("F16", "F32"):
        if base == f"{output_name}-mmproj-{float_type}.gguf":
            return f"vision projector (mmproj), {float_type}", True
    match = GGUF_WEBUI_NAME.match(base)
    if match:
        kind = match["type"].upper()
        label = f"{kind} (not quantized)" if kind in ("BF16", "F16", "F32") else kind
        if match["mtp"]:
            label += ", with the MTP head"
        return label, match["stem"] == output_name
    kind = gguf_kind_from_name(path)
    return {"projector": "vision projector (mmproj)", "adapter": "LoRA adapter"}.get(kind, "model"), False


def generate_card(
    *,
    repo_id: str,
    source: str,
    output_name: str,
    output_kind: str,
    files: list[dict],
    base_model: str | None,
    provenance: dict | None,
) -> str:
    """A minimal, factual model card: what the files are and how the WebUI made them.

    Nothing about quality or safety: the WebUI knows neither.
    """
    metadata: dict[str, Any] = {}
    if base_model:
        metadata["base_model"] = base_model
    tags = []
    if source == "gguf":
        tags.append("gguf")
    else:
        metadata["library_name"] = "peft" if output_kind == "adapter" else "transformers"
    if provenance and provenance.get("kind") == "heretic":
        tags.append("heretic")
    if tags:
        metadata["tags"] = tags
    lines = []
    if metadata:
        lines += ["---", yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True).rstrip(), "---", ""]
    lines += [f"# {repo_id.split('/', 1)[1]}", ""]
    story = _provenance_sentence(output_name, provenance)
    if source == "gguf":
        models = [item for item in files if item["kind"] == "gguf"]
        types = [_gguf_type(item["path"], output_name) for item in models]
        lines.append(f"GGUF files of `{output_name}`." + (f" {story}" if story else ""))
        if models and all(webui for _, webui in types):
            quantized = any(
                not label.startswith(("BF16", "F16", "F32", "vision")) for label, _ in types
            )
            lines += [
                "",
                "They were converted from its Safetensors weights with llama.cpp's `convert_hf_to_gguf.py`"
                + (" and quantized with `llama-quantize`" if quantized else "")
                + " in the Heretic WebUI.",
            ]
        lines += ["", "## Files", "", "| File | Size | Type |", "| --- | --- | --- |"]
        for item, (label, _) in zip(models, types):
            lines.append(f"| `{item['path']}` | {decimal_size(item['size'])} | {label} |")
    else:
        what = "a LoRA adapter (PEFT, Safetensors)" if output_kind == "adapter" else "a model in Safetensors format"
        lines.append(f"This repository holds `{output_name}`, {what}." + (f" {story}" if story else ""))
        lines += ["", "## Files", "", "| File | Size |", "| --- | --- |"]
        for item in files:
            if item["kind"] != "card":
                lines.append(f"| `{item['path']}` | {decimal_size(item['size'])} |")
    lines += [
        "",
        "This card was generated by the Heretic WebUI from what it knows about these files; "
        "it reports no evaluation results.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- Hub errors


NETWORK_ERROR_NAMES = frozenset(
    {
        "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout",
        "TimeoutException", "TransportError", "NetworkError", "ProxyError", "RemoteProtocolError",
        "ConnectionError", "ConnectTimeoutError", "MaxRetryError", "NewConnectionError",
        "OfflineModeIsEnabled",
    }
)


def _status_code(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _is_network_error(exc: BaseException) -> bool:
    seen = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if any(cls.__name__ in NETWORK_ERROR_NAMES for cls in type(current).__mro__):
            return True
        if isinstance(current, (ConnectionError, TimeoutError)) and _status_code(current) is None:
            return True
        current = current.__cause__ or current.__context__
    return False


def hub_error(exc: BaseException, token: str | None = None, action: str = "") -> HFUploadError:
    """What an exception from huggingface_hub means for the user, in zh-TW, without the token."""
    if isinstance(exc, HFUploadError):
        return exc
    status = _status_code(exc)
    text = scrub(str(exc), token).strip().splitlines()
    first = text[0][:300] if text else type(exc).__name__
    if status == 401:
        return HFUploadError(
            403, "token_invalid",
            "Hugging Face 拒絕這個 token（無效、已過期或已撤銷）。請到 https://huggingface.co/settings/tokens "
            "建立具有 write 權限的 token 後重新輸入。",
        )
    if status == 403:
        return HFUploadError(
            403, "token_read_only",
            "這個 token 沒有寫入權限（read token，或 fine-grained token 未授權寫入此命名空間）。"
            f"請改用具有 write 權限的 token。（{first}）",
        )
    if "Invalid metadata in README.md" in first or "README.md" in first and isinstance(exc, ValueError):
        return HFUploadError(400, "card_invalid", f"Hugging Face 不接受模型卡（README.md）的 YAML 前置資料：{first}")
    if status is None and isinstance(exc, OSError) and getattr(exc, "filename", None):
        return HFUploadError(
            500, "local_file",
            f"讀取本機檔案失敗（上傳期間檔案被移動、刪除或權限改變？）：{first}",
        )
    if status is None and _is_network_error(exc):
        return HFUploadError(
            502, "network",
            f"無法連線到 Hugging Face{action}，請檢查網路（或傳輸限速代理）後再試。（{type(exc).__name__}: {first}）",
        )
    prefix = f"Hugging Face 回應 HTTP {status}" if status else "Hugging Face 操作失敗"
    return HFUploadError(502, "hub_error", f"{prefix}{action}：{first}")


# ---------------------------------------------------------------- token identity


def _token_identity(info: dict) -> dict:
    auth = info.get("auth") if isinstance(info.get("auth"), dict) else {}
    access = auth.get("accessToken") if isinstance(auth.get("accessToken"), dict) else {}
    orgs = []
    for org in info.get("orgs") or []:
        if isinstance(org, dict) and isinstance(org.get("name"), str):
            orgs.append({"name": org["name"], "role": org.get("roleInOrg")})
    return {
        "name": info.get("name") if isinstance(info.get("name"), str) else None,
        "orgs": orgs,
        "role": access.get("role"),
        "fine_grained": access.get("fineGrained") if isinstance(access.get("fineGrained"), dict) else None,
        "is_pro": bool(info.get("isPro")),
    }


def check_write_access(identity: dict, namespace: str, repo_id: str, repo_exists: bool) -> tuple[str, list[dict]]:
    """The namespace as the account spells it, and warnings; raises HFUploadError when it cannot write."""
    name = identity["name"]
    if not name:
        raise HFUploadError(502, "hub_error", "Hugging Face 沒有回報這個 token 屬於哪個帳號")
    owners = {name.casefold(): (name, "user", None)}
    for org in identity["orgs"]:
        owners.setdefault(org["name"].casefold(), (org["name"], "org", org.get("role")))
    owner = owners.get(namespace.casefold())
    if owner is None:
        org_names = "、".join(org["name"] for org in identity["orgs"]) or "無"
        raise HFUploadError(
            403, "namespace_mismatch",
            f"命名空間「{namespace}」不屬於這個 token（帳號 {name}；組織：{org_names}）。"
            f"請改用 {name}/… 或你所屬組織的名稱。",
        )
    spelled, owner_type, org_role = owner
    if owner_type == "org" and org_role == "read":
        raise HFUploadError(403, "token_read_only", f"你在組織 {spelled} 只有 read 角色，無法上傳到這個組織。")
    role = identity["role"]
    if role == "read":
        raise HFUploadError(
            403, "token_read_only",
            "這個 token 是 read 權限，無法上傳。請到 https://huggingface.co/settings/tokens 建立 write token。",
        )
    warnings: list[dict] = []
    if role == "fineGrained":
        scoped = (identity["fine_grained"] or {}).get("scoped")
        if not isinstance(scoped, list):
            warnings.append(
                {"code": "token_scope_unknown", "message": "無法從 token 資訊確認寫入權限，開始上傳後才會知道。"}
            )
        else:
            writable = set()
            for entry in scoped:
                if not isinstance(entry, dict) or "repo.write" not in (entry.get("permissions") or []):
                    continue
                entity = entry.get("entity") if isinstance(entry.get("entity"), dict) else {}
                if isinstance(entity.get("name"), str):
                    writable.add((str(entity.get("type")), entity["name"].casefold()))
            namespace_ok = (owner_type, spelled.casefold()) in writable
            repo_ok = repo_exists and ("model", f"{spelled}/{repo_id.split('/', 1)[1]}".casefold()) in writable
            if not namespace_ok and not repo_ok:
                raise HFUploadError(
                    403, "token_read_only",
                    f"這個 fine-grained token 沒有寫入 {spelled} 的權限（repo.write）"
                    + ("" if repo_exists else "，也無法在其下建立 repo")
                    + "。請到 token 設定加上權限，或改用 write token。",
                )
    return spelled, warnings


# ---------------------------------------------------------------- tasks


@dataclass
class HFUploadTask:
    id: str
    status: str
    source: str
    output_name: str
    repo_id: str
    repo_url: str
    private: bool
    created_at: str
    phase: str = "queued"
    gguf_files: list[str] = field(default_factory=list)
    started_at: str | None = None
    finished_at: str | None = None
    files_total: int = 0
    files_committed: int = 0
    bytes_total: int = 0
    bytes_completed: int = 0
    bytes_transferred: int = 0
    group_index: int = 0
    group_count: int = 0
    current_files: list[str] = field(default_factory=list)
    commit_url: str | None = None
    repo_created: bool = False
    deleted_remote: int = 0
    delete_remote_extras: bool = False
    card_source: str | None = None
    limited: bool = False
    error: str | None = None
    error_code: str | None = None
    # Set when a rename of the output moved this record to its new name (see
    # record_recency); records from before renames existed load as None.
    output_renamed_at: str | None = None


@dataclass
class UploadPlan:
    public: dict
    files: list[dict]
    card_text: str | None
    repo_exists: bool
    private: bool
    delete_remote_extras: bool
    label: str


def plan_groups(files: list[dict], target: int = GROUP_TARGET_BYTES) -> list[list[dict]]:
    """The commits of an upload: weights in parts of about target bytes, then the rest.

    An upload no larger than target is one commit.
    """
    if sum(item["size"] for item in files) <= target:
        return [list(files)] if files else []
    heavy = [item for item in files if item["kind"] in ("weights", "gguf")]
    light = [item for item in files if item["kind"] not in ("weights", "gguf")]
    groups: list[list[dict]] = []
    current: list[dict] = []
    size = 0
    for item in heavy:
        current.append(item)
        size += item["size"]
        if size >= target:
            groups.append(current)
            current, size = [], 0
    if current:
        groups.append(current)
    if light:
        groups.append(light)
    return groups


def _default_api_factory(token: str):
    from huggingface_hub import HfApi

    return HfApi(token=token)


def _default_environment() -> dict[str, str]:
    return dict(os.environ)


def _signal_group(process: subprocess.Popen, signum: int) -> None:
    os.killpg(process.pid, signum)


class HFUploadManager:
    """One upload to Hugging Face at a time, run in a child process."""

    def __init__(
        self,
        output_dir: Path,
        data_dir: Path,
        *,
        project_root: Path | None = None,
        api_factory: Callable[[str], Any] = _default_api_factory,
        popen: Callable[..., subprocess.Popen] = subprocess.Popen,
        environment: Callable[[], dict[str, str]] = _default_environment,
        limiter: Callable[[], dict] | None = None,
        writer_busy: Callable[[str, str], str | None] | None = None,
        child_command: Callable[[Path], list[str]] | None = None,
        signal_group: Callable[[subprocess.Popen, int], None] = _signal_group,
        base_card: Callable[[str], Path | None] | None = None,
        group_target: int = GROUP_TARGET_BYTES,
        cancel_timeout: float = CANCEL_TIMEOUT_SECONDS,
    ) -> None:
        self.output_dir = output_dir
        self.records_dir = data_dir
        self.tasks_dir = data_dir / "hf_uploads"
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self.api_factory = api_factory
        self.popen = popen
        self.environment = environment
        self.limiter = limiter or (lambda: {"active": False, "upload_limit_mb_s": None, "route": None})
        self.writer_busy = writer_busy or (lambda _name, _source: None)
        self.child_command = child_command or (
            lambda spec: [sys.executable, "-u", "-m", "app.hf_upload", "--spec", str(spec)]
        )
        self.signal_group = signal_group
        self.base_card = base_card or self._default_base_card
        self.group_target = group_target
        self.cancel_timeout = cancel_timeout
        self.lock = threading.RLock()
        self.current: HFUploadTask | None = None
        self.process: subprocess.Popen | None = None
        self._starting = False
        # (output_name, source) of the upload start() is planning, before it
        # becomes self.current: it reads the output already.
        self._starting_output: tuple[str, str] | None = None
        self._cancel_requested = False
        self._last_persist = 0.0
        self._whoami_cache: dict[str, tuple[float, dict]] = {}
        self._load_latest()

    # ------------------------------------------------------------ records

    def _directory(self, task_id: str) -> Path:
        return self.tasks_dir / task_id

    def _load_latest(self) -> None:
        # Staging views (links and a generated card) of uploads a restart cut off.
        for stage in self.tasks_dir.glob("*/stage"):
            shutil.rmtree(stage, ignore_errors=True)
        paths = sorted(self.tasks_dir.glob("*/task.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        if not paths:
            return
        try:
            task = HFUploadTask(**json.loads(paths[0].read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return
        if task.status in ("queued", "running"):
            task.status = "failed"
            task.phase = "failed"
            task.error = "Web 服務重啟，上傳程序已中斷。重新開始同一個上傳會略過 repo 已有且未變更的檔案。"
            task.error_code = "failed"
            task.finished_at = utc_now()
            self._persist(task, force=True)
        self.current = task

    def _persist(self, task: HFUploadTask, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_persist < PERSIST_INTERVAL_SECONDS:
            return
        self._last_persist = now
        directory = self._directory(task.id)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / "task.json.tmp"
        temporary.write_text(json.dumps(asdict(task), ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(directory / "task.json")

    def _log(self, task: HFUploadTask, message: str, token: str | None = None) -> None:
        line = ANSI.sub("", scrub(message, token)).rstrip()[:LOG_LINE_LIMIT]
        with self.lock:
            directory = self._directory(task.id)
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "run.log").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def _log_tail(self, task_id: str) -> str:
        path = self._directory(task_id) / "run.log"
        try:
            with path.open("rb") as handle:
                size = path.stat().st_size
                handle.seek(max(size - LOG_TAIL_BYTES, 0))
                return handle.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def get(self) -> dict | None:
        with self.lock:
            if self.current is None:
                return None
            result = asdict(self.current)
        result["log"] = self._log_tail(result["id"])
        return result

    def uploaded_repo(self, output_name: str) -> str | None:
        """The repo the newest completed upload of this output's Safetensors went to (see record_recency)."""
        found = []
        for path in self.tasks_dir.glob("*/task.json"):
            record = _read_json(path)
            if (
                record.get("status") == "completed"
                and record.get("source") == "output"
                and record.get("output_name") == output_name
                and isinstance(record.get("repo_id"), str)
            ):
                found.append((record_recency(record), record["repo_id"]))
        return max(found)[1] if found else None

    def reading(self, output_name: str, source: str | None = None) -> bool:
        """Whether the running upload reads this output (or, with source, only that kind of it).

        An upload still being planned by start() counts too.
        """
        with self.lock:
            task = self.current
            readers = [self._starting_output] if self._starting_output else []
            if task is not None and task.status in ("queued", "running"):
                readers.append((task.output_name, task.source))
            return any(
                name == output_name and (source is None or kind == source) for name, kind in readers
            )

    # ------------------------------------------------------------ sources

    def sources(self) -> dict:
        outputs = []
        gguf_root = self.output_dir / GGUF_OUTPUT_DIR_NAME
        gguf_names: set[str] = set()
        directories = sorted(self.output_dir.iterdir()) if self.output_dir.is_dir() else []
        for directory in directories:
            if directory.name.startswith(".") or not directory.is_dir() or directory.is_symlink():
                continue
            kind = output_type(directory)
            if kind is None:
                continue
            files, _ = scan_output(directory)
            gguf = self._gguf_listing(directory.name)
            gguf_names.add(directory.name)
            outputs.append(
                {
                    "name": directory.name,
                    "type": kind,
                    "size": sum(item["size"] for item in files),
                    "file_count": len(files),
                    "has_card": any(item["path"] == "README.md" for item in files),
                    "gguf": gguf,
                }
            )
        gguf_only = []
        folders = sorted(gguf_root.iterdir()) if gguf_root.is_dir() else []
        for folder in folders:
            if folder.name.startswith(".") or folder.name in gguf_names or not folder.is_dir() or folder.is_symlink():
                continue
            listing = self._gguf_listing(folder.name)
            if listing:
                gguf_only.append({"name": folder.name, "gguf": listing})
        return {"outputs": outputs, "gguf_only": gguf_only}

    def _gguf_listing(self, name: str) -> list[dict]:
        folder = self.output_dir / GGUF_OUTPUT_DIR_NAME / name
        if not folder.is_dir() or folder.is_symlink():
            return []
        return [{key: item[key] for key in ("path", "size", "kind")} for item in scan_gguf(folder)]

    # ------------------------------------------------------------ plan

    def _whoami(self, token: str) -> dict:
        key = hashlib.sha256(token.encode()).hexdigest()
        cached = self._whoami_cache.get(key)
        if cached and time.monotonic() - cached[0] < WHOAMI_CACHE_SECONDS:
            return cached[1]
        try:
            info = self.api_factory(token).whoami()
        except Exception as exc:  # noqa: BLE001 - classified for the user
            raise hub_error(exc, token, "（確認 token）") from None
        if not isinstance(info, dict):
            raise HFUploadError(502, "hub_error", "Hugging Face 回傳的帳號資訊格式不正確")
        self._whoami_cache[key] = (time.monotonic(), info)
        return info

    def _repo_state(self, token: str, repo_id: str) -> dict:
        try:
            info = self.api_factory(token).repo_info(repo_id=repo_id, repo_type="model")
        except Exception as exc:  # noqa: BLE001 - classified below
            names = {cls.__name__ for cls in type(exc).__mro__}
            if "GatedRepoError" in names:
                return {"exists": True, "private": None, "files": []}
            if "RepositoryNotFoundError" in names or _status_code(exc) == 404:
                return {"exists": False, "private": None, "files": []}
            raise hub_error(exc, token, "（讀取 repo 資訊）") from None
        files = []
        for sibling in getattr(info, "siblings", None) or []:
            name = getattr(sibling, "rfilename", None)
            if isinstance(name, str):
                files.append(name)
        private = getattr(info, "private", None)
        return {"exists": True, "private": private if isinstance(private, bool) else None, "files": sorted(files)}

    def _source_files(self, request: HFUploadRequest) -> tuple[Path, str, list[dict], list[dict]]:
        name = request.output_name
        if name.startswith("."):
            raise HFUploadError(404, "not_found", "找不到這個模型")
        if request.source == "output":
            if request.gguf_files:
                raise HFUploadError(400, "invalid_selection", "上傳 output 時不可指定 GGUF 檔；GGUF 請另外上傳")
            directory = self.output_dir / name
            if directory.resolve().parent != self.output_dir.resolve():
                raise HFUploadError(404, "not_found", "找不到這個模型")
            kind = output_type(directory)
            if kind is None:
                raise HFUploadError(404, "not_found", f"outputs/{name} 不是完整的合併模型或 Safetensors adapter")
            files, skipped = scan_output(directory)
            if not any(item["kind"] == "weights" for item in files):
                raise HFUploadError(400, "nothing_to_upload", f"outputs/{name} 沒有可上傳的 Safetensors 權重")
            return directory, kind, files, skipped
        if not request.gguf_files:
            raise HFUploadError(400, "invalid_selection", "請至少選一個 GGUF 檔")
        folder = self.output_dir / GGUF_OUTPUT_DIR_NAME / name
        if folder.resolve().parent != (self.output_dir / GGUF_OUTPUT_DIR_NAME).resolve() or not folder.is_dir():
            raise HFUploadError(404, "not_found", f"找不到 outputs/{GGUF_OUTPUT_DIR_NAME}/{name}")
        available = {item["path"]: item for item in scan_gguf(folder)}
        files = []
        for path in request.gguf_files:
            item = available.get(path)
            if item is None:
                raise HFUploadError(404, "not_found", f"{GGUF_OUTPUT_DIR_NAME}/{name} 裡沒有 GGUF 檔「{path}」")
            files.append({**item, "kind": "gguf", "gguf_kind": item["kind"]})
        files.sort(key=lambda item: item["path"])
        return folder, "gguf", files, []

    def _default_base_card(self, base: str) -> Path | None:
        """The model card of a recorded base model, from disk only (outputs, a path, the HF cache)."""
        if "/" not in base:
            path = self.output_dir / base / "README.md"
            return path if not base.startswith(".") and path.is_file() else None
        if base.startswith("/"):
            path = Path(base) / "README.md"
            return path if path.is_file() else None
        hub = hub_id_from_reference(base)
        if not hub:
            return None
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(hub, "README.md")
        except (ImportError, ValueError, OSError):
            return None
        return Path(cached) if isinstance(cached, str) else None

    def _suggest_base(self, output_name: str, source: str, directory: Path, depth: int = 0) -> str | None:
        if source == "gguf":
            uploaded = self.uploaded_repo(output_name)
            if uploaded:
                return uploaded
        provenance = output_provenance(self.records_dir, output_name)
        base = provenance.get("base") if provenance else None
        hub = hub_id_from_reference(base)
        if hub:
            return hub
        if base and "/" not in base and depth < 3 and not base.startswith("."):
            return self.uploaded_repo(base) or self._suggest_base(base, "output", self.output_dir / base, depth + 1)
        adapter_base = _read_json(directory / "adapter_config.json").get("base_model_name_or_path")
        hub = hub_id_from_reference(adapter_base if isinstance(adapter_base, str) else None)
        if hub:
            return hub
        if source == "gguf":
            directory = self.output_dir / output_name
        try:
            text = (directory / "README.md").read_text(encoding="utf-8", errors="replace")[:CARD_TEXT_LIMIT]
        except OSError:
            return None
        for value in card_base_models(front_matter(text)):
            if hub_id_from_reference(value) and not self._card_copied(output_name, text):
                return hub_id_from_reference(value)
        return None

    def _card_copied(self, output_name: str, text: str) -> bool | None:
        """True when the card is its recorded base model's card byte for byte; None when that cannot be told."""
        provenance = output_provenance(self.records_dir, output_name)
        base = provenance.get("base") if provenance else None
        if not base:
            return False
        path = self.base_card(base)
        if path is None:
            return None if provenance.get("kind") == "merge" else False
        try:
            return path.read_text(encoding="utf-8", errors="replace") == text
        except OSError:
            return None

    def plan(
        self,
        request: HFUploadRequest,
        token: str | None,
        token_accepted: Callable[[], None] | None = None,
    ) -> UploadPlan:
        error = repo_id_error(request.repo_id)
        if error:
            raise HFUploadError(400, "invalid_repo_id", error)
        if not token:
            raise HFUploadError(
                400, "no_token",
                "尚未儲存 Hugging Face token。上傳需要具有 write 權限的 token，請在表單輸入（會存放在資料目錄中只有 WebUI 能讀的私有檔案）。",
            )
        directory, kind, files, skipped = self._source_files(request)
        busy = self.writer_busy(request.output_name, request.source)
        if busy:
            raise HFUploadError(409, "output_busy", busy)
        identity = _token_identity(self._whoami(token))
        if token_accepted is not None:
            token_accepted()
        namespace, name = request.repo_id.split("/", 1)
        repo_probe = self._repo_state(token, f"{namespace}/{name}")
        spelled, warnings = check_write_access(identity, namespace, request.repo_id, repo_probe["exists"])
        repo_id = f"{spelled}/{name}"
        repo = repo_probe if spelled == namespace else self._repo_state(token, repo_id)
        remote = set(repo["files"])

        # The card: what is sent as README.md, if anything.
        folder_card = next((item for item in files if item["kind"] == "card"), None)
        files = [item for item in files if item["kind"] != "card"]
        folder_text = None
        if folder_card is not None:
            try:
                folder_text = Path(folder_card["source"]).read_text(encoding="utf-8", errors="replace")
            except OSError:
                folder_text = None
        card_source = request.model_card
        if card_source == "folder" and folder_text is None:
            raise HFUploadError(400, "card_missing", "這個資料夾沒有 README.md，無法使用「資料夾的模型卡」")
        if folder_text is not None and card_source in ("auto", "folder"):
            # Chosen explicitly, the folder's card is sent whatever it says;
            # auto replaces one that describes another model or a local path.
            replace = card_source == "auto"
            card_source = "folder"
            copied = self._card_copied(request.output_name, folder_text)
            local_bases = [value for value in card_base_models(front_matter(folder_text)) if local_reference(value)]
            switched = "，所以改用自動產生的模型卡；要上傳原檔請選「資料夾的 README.md」。" if replace else "。"
            if copied:
                warnings.append(
                    {
                        "code": "card_copied_from_base",
                        "message": "資料夾的 README.md 與基底模型的模型卡完全相同（合併時複製過來的），"
                        "內容描述的是基底模型而不是這個模型" + switched,
                    }
                )
            elif local_bases:
                warnings.append(
                    {
                        "code": "card_local_base_model",
                        "message": f"資料夾的 README.md 把 base_model 寫成本機路徑（{local_bases[0]}），"
                        "上傳會公開這個路徑，Hugging Face 也可能拒絕" + switched,
                    }
                )
            elif copied is None:
                warnings.append(
                    {
                        "code": "card_maybe_from_base",
                        "message": "這個模型是 LoRA 合併的結果，資料夾的 README.md 很可能是合併時從基底模型複製的模型卡；"
                        "請確認內容，或改用自動產生的模型卡。",
                    }
                )
            if replace and (copied or local_bases):
                card_source = "generated"
        elif card_source == "auto":
            card_source = "remote" if "README.md" in remote else "generated"
        suggestion = self._suggest_base(request.output_name, request.source, directory)
        base_model = suggestion if request.card_base_model is None else (request.card_base_model or None)
        card_text = None
        card_file = None
        if card_source == "folder":
            assert folder_card is not None and folder_text is not None
            card_text = folder_text
            card_file = {**folder_card, "generated": False}
            if "[More Information Needed]" in folder_text:
                warnings.append(
                    {
                        "code": "card_template",
                        "message": "資料夾的 README.md 是 PEFT 自動產生的空白範本（多處「[More Information Needed]」）。",
                    }
                )
        elif card_source == "generated":
            card_text = generate_card(
                repo_id=repo_id,
                source=request.source,
                output_name=request.output_name,
                output_kind=kind,
                files=files,
                base_model=base_model,
                provenance=output_provenance(self.records_dir, request.output_name),
            )
            card_file = {
                "path": "README.md",
                "size": len(card_text.encode("utf-8")),
                "kind": "card",
                "source": None,
                "mtime_ns": 0,
                "generated": True,
            }
        if card_file is not None:
            files.append(card_file)
            files.sort(key=lambda item: item["path"])
        for item in files:
            item.setdefault("generated", False)

        # Visibility, overwrites, remote extras.
        visibility_after = (
            ("private" if repo["private"] else "public") if repo["exists"] and repo["private"] is not None
            else "private" if request.private or repo["exists"] else "public"
        )
        paths = [item["path"] for item in files]
        overwrites = sorted(remote.intersection(paths))
        remote_only = sorted(remote.difference(paths).difference({".gitattributes"}))
        total = sum(item["size"] for item in files)
        too_large = [item for item in files if item["size"] >= MAX_FILE_BYTES]
        if too_large:
            raise HFUploadError(
                400, "file_too_large",
                f"{too_large[0]['path']}（{format_bytes(too_large[0]['size'])}）超過 Hugging Face 單一檔案 500 GB 的上限；"
                "請先分割（GGUF 可用 llama-gguf-split）。",
            )
        if visibility_after == "public":
            warnings.append(
                {
                    "code": "public_repo",
                    "message": "這個 repo 是公開的：上傳的檔案會立即公開，任何人都能下載。"
                    if repo["exists"]
                    else "會建立公開 repo：上傳的檔案會立即公開，任何人都能下載。",
                }
            )
        if repo["exists"] and repo["private"] is not None and repo["private"] != request.private:
            warnings.append(
                {
                    "code": "visibility_unchanged",
                    "message": f"repo 已存在且目前是{'私有' if repo['private'] else '公開'}的；"
                    "上傳不會改變 repo 的可見性，要變更請到 Hugging Face 的 repo 設定。",
                }
            )
        has_remote_card = "README.md" in remote
        if card_file is None and not has_remote_card:
            warnings.append({"code": "no_card", "message": "這次上傳不含模型卡，repo 也沒有 README.md。"})
        if card_file is not None and has_remote_card:
            warnings.append({"code": "card_overwrites_remote", "message": "會以這份模型卡取代 repo 現有的 README.md。"})
        if card_source == "remote":
            card_has_license = True  # the repo's own card is not read
        else:
            card_has_license = bool(card_text and (front_matter(card_text) or {}).get("license"))
        has_license_file = any(item["kind"] == "license" for item in files) or any(
            LICENSE_NAME.match(path.rsplit("/", 1)[-1]) for path in remote
        )
        if not has_license_file and not card_has_license:
            warnings.append(
                {
                    "code": "no_license",
                    "message": "沒有 LICENSE 檔，模型卡也沒有 license 欄位；衍生模型通常須遵守基底模型的授權，請確認後自行補上。",
                }
            )
        if request.source == "output" and (directory / ".cache" / "huggingface" / "download").is_dir():
            warnings.append(
                {
                    "code": "downloaded_model",
                    "message": "這個資料夾是從 Hugging Face 下載的模型；重新上傳他人的模型前請確認授權允許再散布。",
                }
            )
        if overwrites:
            warnings.append(
                {"code": "overwrites", "message": f"repo 中已有的 {len(overwrites)} 個同名檔案會被取代（內容相同的會略過）。"}
            )
        if request.delete_remote_extras and remote_only:
            warnings.append(
                {
                    "code": "deletes_remote",
                    "message": f"上傳完成後會刪除 repo 中不在這次上傳裡的 {len(remote_only)} 個檔案（.gitattributes 保留）。",
                }
            )
        large = [item for item in files if item["size"] >= RECOMMENDED_FILE_BYTES]
        if large:
            warnings.append(
                {
                    "code": "large_file",
                    "message": f"{large[0]['path']} 大於 200 GB，超過 Hugging Face 建議的單檔大小，上傳與下載都較容易中斷。",
                }
            )
        if (
            visibility_after == "private"
            and total > FREE_PRIVATE_STORAGE_BYTES
            and spelled.casefold() == identity["name"].casefold()
            and not identity["is_pro"]
        ):
            warnings.append(
                {
                    "code": "private_quota",
                    "message": f"免費帳號的私有儲存空間上限是 100 GB，這次上傳 {decimal_size(total)}，可能會因超過額度而失敗。",
                }
            )
        limiter = self.limiter() or {}
        label = request.output_name if request.source == "output" else f"GGUF files of {request.output_name}"
        public_files = [
            {"path": item["path"], "size": item["size"], "kind": item["kind"], "generated": item["generated"]}
            for item in files
        ]
        card = {
            "source": card_source,
            "text": card_text[:CARD_TEXT_LIMIT] if card_text is not None else None,
            "truncated": card_text is not None and len(card_text) > CARD_TEXT_LIMIT,
            "base_model": (
                base_model if card_source == "generated"
                else (card_base_models(front_matter(card_text)) or [None])[0] if card_text else None
            ),
            "base_model_suggestion": suggestion,
        }
        digest_source = {
            "source": request.source,
            "output_name": request.output_name,
            "repo_id": repo_id,
            "private": request.private,
            "visibility_after": visibility_after,
            "repo": [repo["exists"], repo["private"]],
            "files": [[item["path"], item["size"], item["mtime_ns"]] for item in files],
            "card": hashlib.sha256((card_text or "").encode("utf-8")).hexdigest(),
            "card_source": card_source,
            "delete": request.delete_remote_extras,
            "remote_only": remote_only if request.delete_remote_extras else [],
        }
        digest = hashlib.sha256(json.dumps(digest_source, sort_keys=True).encode("utf-8")).hexdigest()
        public = {
            "digest": digest,
            "source": request.source,
            "output_name": request.output_name,
            "output_type": kind,
            "repo_id": repo_id,
            "repo_url": f"{HUB_URL}/{repo_id}",
            "token_user": identity["name"],
            "repo": {
                "exists": repo["exists"],
                "private": repo["private"] if repo["exists"] else None,
                "file_count": len(repo["files"]) if repo["exists"] else None,
            },
            "visibility_after": visibility_after,
            "files": public_files,
            "file_count": len(files),
            "total_bytes": total,
            "skipped": skipped[:LIST_LIMIT],
            "skipped_count": len(skipped),
            "overwrites": overwrites[:LIST_LIMIT],
            "overwrite_count": len(overwrites),
            "remote_only": remote_only[:LIST_LIMIT],
            "remote_only_count": len(remote_only),
            "delete_remote_extras": request.delete_remote_extras,
            "card": card,
            "warnings": warnings,
            "limiter": {
                "active": bool(limiter.get("active")),
                "upload_limit_mb_s": limiter.get("upload_limit_mb_s"),
            },
        }
        return UploadPlan(
            public=public,
            files=files,
            card_text=card_text if card_source == "generated" else None,
            repo_exists=repo["exists"],
            private=request.private,
            delete_remote_extras=request.delete_remote_extras,
            label=label,
        )

    # ------------------------------------------------------------ start / run / cancel

    def start(
        self,
        request: HFUploadStartRequest,
        token: str | None,
        token_accepted: Callable[[], None] | None = None,
    ) -> HFUploadTask:
        with self.lock:
            if self._starting or (self.current and self.current.status in ("queued", "running")):
                raise HFUploadError(409, "busy", "已有 Hugging Face 上傳任務正在執行")
            busy = self.writer_busy(request.output_name, request.source)
            if busy:
                raise HFUploadError(409, "output_busy", busy)
            self._starting = True
            self._starting_output = (request.output_name, request.source)
        try:
            plan = self.plan(request, token, token_accepted)
            if plan.public["digest"] != request.plan_digest:
                raise HFUploadError(
                    409, "plan_changed",
                    "上傳內容在確認後有變動（檔案、模型卡或 repo 狀態），請重新檢視上傳計畫後再確認。",
                )
            with self.lock:
                busy = self.writer_busy(request.output_name, request.source)
                if busy:
                    raise HFUploadError(409, "output_busy", busy)
                groups = plan_groups(plan.files, self.group_target)
                task = HFUploadTask(
                    id=uuid.uuid4().hex[:12],
                    status="queued",
                    source=request.source,
                    output_name=request.output_name,
                    gguf_files=list(request.gguf_files),
                    repo_id=plan.public["repo_id"],
                    repo_url=plan.public["repo_url"],
                    private=request.private,
                    created_at=utc_now(),
                    files_total=len(plan.files),
                    bytes_total=plan.public["total_bytes"],
                    group_count=len(groups),
                    delete_remote_extras=request.delete_remote_extras,
                    card_source=plan.public["card"]["source"],
                )
                self.current = task
                self.process = None
                self._cancel_requested = False
                self._persist(task, force=True)
                self._log(task, f"上傳 {plan.label} → {task.repo_url}（{len(plan.files)} 個檔案，{format_bytes(task.bytes_total)}，分 {len(groups)} 次提交）")
                for warning in plan.public["warnings"]:
                    self._log(task, f"注意：{warning['message']}")
                threading.Thread(target=self._run, args=(task, plan, groups, token), daemon=True).start()
                return task
        finally:
            with self.lock:
                self._starting = False
                self._starting_output = None

    def _stage(self, task: HFUploadTask, plan: UploadPlan, groups: list[list[dict]]) -> list[dict]:
        """A folder per commit with links to the files to send: the only thing the child reads."""
        stage = self._directory(task.id) / "stage"
        shutil.rmtree(stage, ignore_errors=True)
        staged = []
        for index, group in enumerate(groups, 1):
            folder = stage / f"part-{index:03d}"
            folder.mkdir(parents=True)
            for item in group:
                target = folder.joinpath(*item["path"].split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                if item["source"] is None:
                    target.write_text(plan.card_text or "", encoding="utf-8")
                else:
                    target.symlink_to(Path(item["source"]).resolve())
            staged.append(
                {
                    "dir": str(folder),
                    "files": [item["path"] for item in group],
                    "bytes": sum(item["size"] for item in group),
                }
            )
        return staged

    def _child_environment(self, token: str) -> dict[str, str]:
        env = dict(self.environment())
        env.update(
            {
                "HF_TOKEN": token,
                "HUGGING_FACE_HUB_TOKEN": token,
                "PYTHONUNBUFFERED": "1",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "TERM": "dumb",
                "NO_COLOR": "1",
            }
        )
        return env

    def _run(self, task: HFUploadTask, plan: UploadPlan, groups: list[list[dict]], token: str) -> None:
        state = {"done_bytes": 0, "done_files": 0, "group_bytes": 0, "transferred_before": 0,
                 "transferred": 0, "done": False, "error": None}
        with self.lock:
            if self._cancel_requested:
                return
            task.status = "running"
            task.phase = "preparing"
            task.started_at = utc_now()
            self._persist(task, force=True)
        stage_root = self._directory(task.id) / "stage"
        exit_code: int | None = None
        try:
            staged = self._stage(task, plan, groups)
            card_path = None
            if any(item["path"] == "README.md" for item in plan.files):
                card_path = str(Path(staged[-1]["dir"]) / "README.md")
            spec = {
                "repo_id": task.repo_id,
                "repo_exists": plan.repo_exists,
                "private": plan.private,
                "label": plan.label,
                "groups": staged,
                "card": card_path,
                "delete_remote_extras": plan.delete_remote_extras,
                "keep": [item["path"] for item in plan.files],
            }
            spec_path = self._directory(task.id) / "spec.json"
            spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
            env = self._child_environment(token)
            limiter = self.limiter() or {}
            route = env.get("HTTPS_PROXY") or env.get("https_proxy")
            with self.lock:
                task.limited = bool(route) and route == limiter.get("route")
                self._persist(task, force=True)
            self._log(
                task,
                "傳輸限速：此上傳經過限速器（上傳上限 "
                + (f"{limiter.get('upload_limit_mb_s'):g} MB/s" if limiter.get("upload_limit_mb_s") else "未設定")
                + "）" if task.limited else "傳輸限速：未開啟，此上傳不限速",
            )
            with self.lock:
                if self._cancel_requested:
                    return
                process = self.popen(
                    self.child_command(spec_path),
                    cwd=str(self.project_root),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    start_new_session=True,
                )
                self.process = process
            del env
            assert process.stdout is not None
            for line in process.stdout:
                line = line.rstrip("\n")
                if line.startswith(EVENT_PREFIX):
                    try:
                        event = json.loads(line[len(EVENT_PREFIX):])
                    except ValueError:
                        event = None
                    if isinstance(event, dict):
                        self._handle_event(task, event, state, token)
                        continue
                if line.strip():
                    self._log(task, line, token)
            exit_code = process.wait()
        except Exception as exc:  # noqa: BLE001 - reported on the task
            state["error"] = ("failed", f"無法執行上傳：{scrub(str(exc), token)}")
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)
            with self.lock:
                self.process = None
                if self._cancel_requested:
                    task.status = "cancelled"
                    task.phase = "cancelled"
                    task.error = task.error or "使用者取消上傳"
                    task.error_code = "cancelled"
                elif exit_code == 0 and state["done"]:
                    task.status = "completed"
                    task.phase = "completed"
                    task.files_committed = task.files_total
                    task.bytes_completed = task.bytes_total
                    task.current_files = []
                else:
                    code, message = state["error"] or (
                        "failed", f"上傳程序異常結束（結束碼 {exit_code}）"
                    )
                    task.status = "failed"
                    task.phase = "failed"
                    task.error = scrub(message, token)
                    task.error_code = code
                task.finished_at = utc_now()
                self._persist(task, force=True)
            if task.status == "completed":
                self._log(task, f"上傳完成：{task.repo_url}")
            elif task.status == "failed":
                self._log(task, f"錯誤：{task.error}")
            else:
                self._log(task, f"已取消；已提交 {task.files_committed} 個檔案留在 repo 中")

    def _handle_event(self, task: HFUploadTask, event: dict, state: dict, token: str) -> None:
        kind = event.get("event")

        def number(key: str) -> int:
            value = event.get(key)
            return value if isinstance(value, int) and value >= 0 else 0

        if kind == "log":
            self._log(task, str(event.get("message", "")), token)
            return
        with self.lock:
            if kind == "phase" and event.get("phase") in PHASES and not self._cancel_requested:
                task.phase = event["phase"]
            elif kind == "repo":
                task.repo_created = bool(event.get("created"))
            elif kind == "group_start":
                task.group_index = number("index")
                state["group_bytes"] = number("bytes")
                files = event.get("files")
                task.current_files = [str(path) for path in files[:20]] if isinstance(files, list) else []
            elif kind == "progress":
                current = min(number("bytes_completed"), state["group_bytes"])
                task.bytes_completed = state["done_bytes"] + current
                state["transferred"] = number("bytes_transferred")
                task.bytes_transferred = state["transferred_before"] + state["transferred"]
                task.files_committed = state["done_files"] + number("files_committed")
            elif kind == "group_done":
                state["done_bytes"] += state["group_bytes"]
                state["done_files"] += number("files")
                state["transferred_before"] += state["transferred"]
                state["transferred"] = 0
                task.bytes_completed = state["done_bytes"]
                task.bytes_transferred = state["transferred_before"]
                task.files_committed = state["done_files"]
                if isinstance(event.get("commit_url"), str):
                    task.commit_url = event["commit_url"][:500]
            elif kind == "deleted":
                task.deleted_remote = number("count")
            elif kind == "done":
                state["done"] = True
                if isinstance(event.get("commit_url"), str):
                    task.commit_url = event["commit_url"][:500]
            elif kind == "error":
                code = event.get("code") if isinstance(event.get("code"), str) else "failed"
                state["error"] = (code[:40], scrub(str(event.get("message") or "上傳失敗"), token)[:2000])
            elif kind == "cancelled":
                pass
            self._persist(task, force=kind in ("group_done", "done", "error", "repo", "phase"))

    def cancel(self) -> dict:
        with self.lock:
            task = self.current
            if task is None or task.status not in ("queued", "running"):
                raise HFUploadError(409, "no_task", "目前沒有執行中的上傳")
            self._cancel_requested = True
            task.status = "cancelled"
            task.phase = "cancelled"
            task.error = "使用者取消上傳"
            task.error_code = "cancelled"
            process = self.process
            self._persist(task, force=True)
        if process is not None and process.poll() is None:
            try:
                self.signal_group(process, signal.SIGTERM)
                process.wait(timeout=self.cancel_timeout)
            except subprocess.TimeoutExpired:
                try:
                    self.signal_group(process, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            except ProcessLookupError:
                pass
        return self.get() or {}


# ---------------------------------------------------------------- child process


class _Emitter:
    def __init__(self, token: str | None, stream=None) -> None:
        self.token = token
        self.stream = stream or sys.stdout
        self.lock = threading.Lock()

    def __call__(self, event: str, **values) -> None:
        payload = json.dumps({"event": event, **values}, ensure_ascii=False)
        with self.lock:
            self.stream.write(EVENT_PREFIX + scrub(payload, self.token) + "\n")
            self.stream.flush()


class ProgressHook:
    """Reports the progress of huggingface_hub's upload pipeline as events.

    huggingface_hub 2.x's upload_folder draws its progress with
    _upload_pipeline._LiveDisplay, fed by hf_xet's progress callbacks; this
    swaps in a subclass that keeps the counters and reports them every
    interval instead of drawing. Without that class (another version) nothing
    is installed and only the per-commit events report progress. Nothing in
    here may break the upload: every failure is swallowed.
    """

    def __init__(self, emit: Callable[..., None], interval: float = 1.0) -> None:
        self.emit = emit
        self.interval = interval
        self.group = 0

    def install(self, module=None) -> bool:
        try:
            if module is None:
                from huggingface_hub import _upload_pipeline as module  # noqa: PLC0415
            base = module._LiveDisplay
        except (ImportError, AttributeError):
            return False
        hook = self

        class ReportingDisplay(base):  # type: ignore[misc, valid-type]
            def __init__(self, total_files: int, enabled: bool = True) -> None:
                try:
                    super().__init__(total_files, enabled=False)
                except TypeError:
                    super().__init__(total_files)
                self._tty = False
                # The parent's callbacks only count while the display is active.
                self._active = True
                self._webui_processed = 0
                self._webui_stop = threading.Event()
                self._webui_thread: threading.Thread | None = None

            def start(self) -> None:
                self._webui_thread = threading.Thread(target=self._webui_loop, daemon=True)
                self._webui_thread.start()

            def close(self) -> None:
                self._webui_stop.set()
                if self._webui_thread is not None:
                    self._webui_thread.join(timeout=5)
                hook.report(self)

            def new_xet_callback(self):
                try:
                    inner = super().new_xet_callback()
                except Exception:  # noqa: BLE001
                    inner = None
                previous = 0

                def callback(group_report, item_reports):
                    nonlocal previous
                    if inner is not None:
                        try:
                            inner(group_report, item_reports)
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        done = int(getattr(group_report, "total_bytes_completed", 0) or 0)
                        self._webui_processed += max(0, done - previous)
                        previous = done
                    except Exception:  # noqa: BLE001
                        pass

                return callback

            def _webui_loop(self) -> None:
                while not self._webui_stop.wait(hook.interval):
                    hook.report(self)

        module._LiveDisplay = ReportingDisplay
        return True

    def report(self, display) -> None:
        try:
            done = getattr(display, "_xet_done", set())
            self.emit(
                "progress",
                group=self.group,
                bytes_completed=int(getattr(display, "_webui_processed", 0)),
                bytes_transferred=int(getattr(display, "_xet_bytes", 0)),
                files_total=int(getattr(display, "_total", 0)),
                files_checked=int(getattr(display, "_prepared", 0)),
                files_uploaded=len(done) if hasattr(done, "__len__") else 0,
                files_committed=int(getattr(display, "_committed", 0)),
            )
        except Exception:  # noqa: BLE001
            pass


def run_upload(spec: dict, api, emit: Callable[..., None], hook: ProgressHook | None = None) -> None:
    """The child's work: create the repo if needed, one upload_folder per part, then deletions."""
    repo_id = spec["repo_id"]
    emit("phase", phase="preparing")
    if spec.get("card"):
        validate = getattr(api, "_validate_yaml", None)
        if callable(validate):
            # Before hours of weights: upload_folder only checks the card when
            # it reaches the last part.
            validate(content=Path(spec["card"]).read_text(encoding="utf-8"), repo_type="model")
    if spec.get("repo_exists"):
        emit("repo", created=False, url=f"{HUB_URL}/{repo_id}")
    else:
        emit("log", message=f"建立{'私有' if spec.get('private', True) else '公開'} repo：{repo_id}")
        api.create_repo(repo_id=repo_id, repo_type="model", private=bool(spec.get("private", True)), exist_ok=True)
        emit("repo", created=True, url=f"{HUB_URL}/{repo_id}")
    groups = spec["groups"]
    last_url = None
    for index, group in enumerate(groups, 1):
        if hook is not None:
            hook.group = index
        message = f"Upload {spec['label']}" + (f" (part {index}/{len(groups)})" if len(groups) > 1 else "")
        emit("group_start", index=index, count=len(groups), files=group["files"], bytes=group["bytes"])
        emit("phase", phase="uploading")
        emit(
            "log",
            message=f"上傳第 {index}/{len(groups)} 部分：{len(group['files'])} 個檔案，{format_bytes(group['bytes'])}",
        )
        info = api.upload_folder(
            repo_id=repo_id, repo_type="model", folder_path=group["dir"], commit_message=message
        )
        last_url = getattr(info, "commit_url", None)
        emit("group_done", index=index, files=len(group["files"]), commit_url=last_url)
        emit("log", message=f"第 {index}/{len(groups)} 部分已提交" + (f"：{last_url}" if last_url else ""))
    if spec.get("delete_remote_extras"):
        emit("phase", phase="deleting")
        keep = set(spec.get("keep") or []) | {".gitattributes"}
        extras = sorted(set(api.list_repo_files(repo_id=repo_id, repo_type="model")) - keep)
        if extras:
            from huggingface_hub import CommitOperationDelete  # noqa: PLC0415

            info = api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=[CommitOperationDelete(path_in_repo=path) for path in extras],
                commit_message=f"Delete files not in the upload of {spec['label']}",
            )
            last_url = getattr(info, "commit_url", None) or last_url
            emit("log", message=f"已刪除 repo 中不在這次上傳裡的 {len(extras)} 個檔案")
        emit("deleted", count=len(extras))
    emit("done", commit_url=last_url, repo_url=f"{HUB_URL}/{repo_id}")


def _interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt


def child_main(argv: list[str] | None = None, api_factory: Callable[[str], Any] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Heretic WebUI: upload to Hugging Face (internal)")
    parser.add_argument("--spec", required=True)
    args = parser.parse_args(argv)
    token = os.environ.get("HF_TOKEN") or None
    emit = _Emitter(token)
    signal.signal(signal.SIGTERM, _interrupt)
    if not token:
        emit("error", code="no_token", message="上傳程序沒有收到 Hugging Face token")
        return 1
    try:
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        emit("error", code="failed", message=f"無法讀取上傳設定：{exc}")
        return 1
    try:
        api = (api_factory or _default_api_factory)(token)
        try:
            from huggingface_hub.utils import logging as hub_logging  # noqa: PLC0415

            hub_logging.set_verbosity_warning()
        except ImportError:
            pass
        hook = ProgressHook(emit)
        hook.install()
        run_upload(spec, api, emit, hook)
        return 0
    except KeyboardInterrupt:
        emit("cancelled")
        return 130
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        error = hub_error(exc, token)
        emit("error", code=error.code, message=error.message)
        return 1


if __name__ == "__main__":
    sys.exit(child_main())
