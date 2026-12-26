# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import fnmatch
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urlsplit

import yaml
from .task_stop import TaskStop
from .merge_prompt import PREVIOUS_PROMPT, saved_system

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError


LLAMA_CPP_DIR = Path(os.getenv("LLAMA_CPP_DIR", "/opt/llama.cpp"))
GGUF_OUTPUT_DIR_NAME = ".gguf"
# Vision encoders convert to roughly a gigabyte of f16; keep a little headroom.
PROJECTOR_DISK_RESERVE = 3 * 1024**3
# The one projector written in f32 is also a large one: Muse Glimmer 1.5's is
# 7.2 GiB (3.6 GiB in f16).
PROJECTOR_F32_RESERVE_FACTOR = 4
INDEPENDENT_COPY_MARKER = ".heretic-independent-copy"
# Architectures whose safetensors import is broken in current Ollama releases;
# route them through the local llama.cpp conversion instead. Qwen3.5/3.6 VL:
# Ollama 0.31.2's converter emits block_count including the MTP layer without
# the mtp.* tensors (missing tensor 'blk.64.attn_norm.weight') and a projector
# blob its CLIP loader rejects, so the created model cannot load.
# Qwen4: only Ollama 0.40.21+ runs it, and from 0.34.1 Ollama no longer builds
# GGUFs from safetensors, so llama.cpp has to do the conversion.
GGUF_REQUIRED_ARCHITECTURES = {
    "Gemma4UnifiedForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration",
}
# Oldest Ollama whose bundled llama.cpp loads the GGUF this image's llama.cpp
# writes. Qwen4: the qwen4 manifests in Ollama's library carry
# "requires": "0.40.21". Qwen3.5 family: the converter writes the merged
# attn_qkv_gate / ssm_beta_alpha tensors, for the dense models since llama.cpp
# #32102, which Ollama first bundles in 0.40.18, and for the MoE models since
# #35001 (2026-12-17), which is in the b13494 that Ollama 0.40.25 bundles;
# the llama.cpp of 0.40.24, released the same day, is not known to have it.
GGUF_MIN_OLLAMA_VERSION = {
    "Qwen4MoeForConditionalGeneration": (0, 40, 21),
    "Qwen3_5ForConditionalGeneration": (0, 40, 18),
    "Qwen3_5MoeForConditionalGeneration": (0, 40, 25),
}
# Muse Glimmer 1.5 lays its image positions out differently from 1.0, so its
# projector has a type of its own (clip.vision.projector_type
# "muse-glimmer-1.5", llama.cpp #35153). Ollama loads it from 0.40.25, the
# release that adds the model; an older llama.cpp reads the vision encoder as
# 1.0's and the model then answers every image with one repeated token.
GLIMMER_1_5_PROJECTOR_MIN_OLLAMA_VERSION = (0, 40, 25)
PROJECTOR_OUTTYPES = ("f16", "f32")


def is_glimmer_1_5(directory: Path) -> bool:
    """Whether config.json describes Muse Glimmer 1.5, the way llama.cpp's converter tells it from 1.0."""
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(config, dict):
        return False
    vision = config.get("vision_config")
    architectures = config.get("architectures") or []
    return (
        "MuseGlimmerForConditionalGeneration" in architectures
        and isinstance(vision, dict)
        and bool(vision.get("use_ij_pos_encoding"))
    )


def projector_outtype(directory: Path) -> str:
    """The float type llama.cpp writes a model's projector in.

    f16, except for Muse Glimmer 1.5: the llama.cpp of Ollama 0.40.25 (b13494)
    runs that vision encoder in half precision when its weights are f16, most
    of the image embeddings come out non-finite, and the model answers every
    image with one repeated token and then fails on plain text too until it
    is reloaded (llama.cpp #35195, fixed from b13514). With f32 weights the
    encoder runs in f32: on Ollama 0.40.25 with an RTX 5090 the f16 projector
    failed on every image and the f32 one read them correctly.
    """
    return "f32" if is_glimmer_1_5(directory) else "f16"
QUANTIZED_SIZE_RATIOS = {
    "q2_K": 0.2,
    "q3_K_M": 0.28,
    "q4_K_M": 0.4,
    "q6_K": 0.55,
    "q8_0": 0.65,
}
# What llama-quantize produces on the GGUF import path.
GGUF_QUANTIZE_TYPES = tuple(QUANTIZED_SIZE_RATIOS)
# What Ollama's own engine quantizes a Safetensors import to; it runs such a
# model from the Safetensors weights, without a GGUF. The list is Ollama
# 0.40.21's answer to any other type on that path: "unsupported quantize type
# \"q4_K_M\": supported types are int4, int8, nvfp4, mxfp4, mxfp8".
SAFETENSORS_QUANTIZE_TYPES = ("int4", "nvfp4", "mxfp4", "int8", "mxfp8")
# From this release Ollama no longer builds a GGUF from Safetensors, so a GGUF
# quantization type on the Safetensors path fails at /api/create, after the
# whole upload. Older releases are left to answer for themselves.
SAFETENSORS_NATIVE_SINCE = (0, 34, 1)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def format_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"


def complete_safetensors_directory(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            shards = set(index["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError):
            return False
        return bool(shards) and all((directory / shard).is_file() for shard in shards)
    return (directory / "model.safetensors").is_file()


def model_architectures(directory: Path) -> list[str]:
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        architectures = config.get("architectures", [])
        return [value for value in architectures if isinstance(value, str)]
    except (OSError, ValueError, TypeError):
        return []


def ollama_compatibility_error(version: str, architectures: list[str]) -> str | None:
    # Confirmed against real Ollama responses. Keep this version-specific so a
    # future Ollama release can add support without being blocked by the WebUI.
    # 0.31.2 + Qwen3.5/3.6: /api/create succeeds but the produced GGUF cannot
    # load (missing MTP tensor, broken projector blob).
    qwen35 = {"Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"}
    unsupported = {
        "0.30.6": {"Gemma4UnifiedForConditionalGeneration"},
        "0.31.2": qwen35,
    }
    matched = unsupported.get(version, set()).intersection(architectures)
    if matched:
        architecture = sorted(matched)[0]
        return (
            f"Ollama {version} 不支援 {architecture}，從 Safetensors 匯入會產生無法載入的模型。"
            "請更新至支援此架構的 Ollama，或改用 GGUF 匯入格式（由 WebUI 內建的 llama.cpp 轉換）。"
        )
    return None


def quantize_format_error(quantize: str | None, resolved_format: str) -> str | None:
    """Why this quantization type cannot be used on this import path, if it cannot."""
    if quantize in SAFETENSORS_QUANTIZE_TYPES and resolved_format == "gguf":
        return (
            f"量化類型 {quantize} 只適用 Safetensors 匯入路徑（由 Ollama 自行量化）；"
            f"GGUF 路徑由 llama.cpp 量化，請改選 {'、'.join(GGUF_QUANTIZE_TYPES)}，"
            "或把匯入路徑改成 Safetensors"
        )
    return None


def ollama_quantize_error(version: str, quantize: str | None) -> str | None:
    """Why this Ollama refuses a quantization type on the Safetensors path, if it does."""
    if quantize not in GGUF_QUANTIZE_TYPES:
        return None
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if not match or tuple(int(part) for part in match.groups()) < SAFETENSORS_NATIVE_SINCE:
        return None
    since = ".".join(str(part) for part in SAFETENSORS_NATIVE_SINCE)
    return (
        f"Ollama {version} 的 Safetensors 匯入路徑不接受 {quantize}：{since} 起 Ollama 不再把 "
        f"Safetensors 轉成 GGUF，這條路徑只能量化成 {'、'.join(SAFETENSORS_QUANTIZE_TYPES)}。"
        "請改選其中一種，或把匯入路徑改成 GGUF（由 WebUI 內建的 llama.cpp 轉換並量化）。"
    )


def ollama_projector_version_error(version: str, directory: Path) -> str | None:
    """Why this Ollama cannot use the projector llama.cpp will convert, if it cannot."""
    if not is_glimmer_1_5(directory):
        return None
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if not match or tuple(int(part) for part in match.groups()) >= GLIMMER_1_5_PROJECTOR_MIN_OLLAMA_VERSION:
        return None
    required = ".".join(str(part) for part in GLIMMER_1_5_PROJECTOR_MIN_OLLAMA_VERSION)
    return (
        f"Ollama {version} 無法使用 Muse Glimmer 1.5 的視覺 projector，"
        f"請先將 Ollama 更新至 {required} 以上，或取消「附加視覺 projector」只匯入文字模型。"
    )


def ollama_gguf_version_error(version: str, architectures: list[str]) -> str | None:
    """Why this Ollama cannot load the GGUF llama.cpp will produce, if it cannot."""
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if not match:
        return None
    current = tuple(int(part) for part in match.groups())
    for architecture in architectures:
        minimum = GGUF_MIN_OLLAMA_VERSION.get(architecture)
        if minimum and current < minimum:
            required = ".".join(str(part) for part in minimum)
            return (
                f"Ollama {version} 無法載入 {architecture} 的 GGUF，"
                f"請先將 Ollama 更新至 {required} 以上再匯入。"
            )
    return None


def conversion_source_error(source: Path) -> str | None:
    """Why llama.cpp cannot write a loadable GGUF from this directory, if it cannot.

    Qwen4 keeps a tiktoken tokenizer at the root and the BPE merges and chat
    template under tokenizer-compat/. Without that folder the converter still
    exits 0, but the GGUF has no merges and no runtime can load it ("cannot
    find tokenizer merges in model file").
    """
    if "Qwen4MoeForConditionalGeneration" not in model_architectures(source):
        return None
    if (source / "tokenizer.json").is_file():
        return None
    if (source / "tokenizer-compat" / "tokenizer.json").is_file():
        return None
    return (
        "此 Qwen4 模型缺少 tokenizer-compat/tokenizer.json，llama.cpp 轉出的 GGUF 會沒有 "
        "BPE merges 而無法載入。合併時以 Hugging Face model ID（例如 Qwen/Qwen4-35B-A3B）"
        "當基底就會帶入這個資料夾；現有的 output 可把原始 repo 的 tokenizer-compat/ 放進去後再匯入。"
    )


# Ollama rejects a name whose namespace, model or tag component exceeds
# 80 characters (types/model/name.go isValidLen; confirmed against a live
# server: 80 passes, 81 returns "invalid model name").
OLLAMA_NAME_COMPONENT_LIMIT = 80


def ollama_model_name_error(name: str) -> str | None:
    """Reject names Ollama would refuse, before any conversion or upload.

    /api/create only runs after the multi-GB blob upload, so a bad name
    discovered there wastes the whole transfer.
    """
    body, _, tag = name.partition(":")
    components = body.split("/") + ([tag] if tag else [])
    if len(body.split("/")) > 3:
        return "Ollama 名稱最多只能有三段（registry/namespace/模型名）"
    for component in components:
        if not component:
            return "Ollama 名稱不可包含空白的段（連續的 / 或 :）"
        if len(component) > OLLAMA_NAME_COMPONENT_LIMIT:
            return (
                f"Ollama 名稱的每一段（namespace、模型名、tag）最長 {OLLAMA_NAME_COMPONENT_LIMIT} 字元："
                f"「{component}」有 {len(component)} 字元，請縮短 {len(component) - OLLAMA_NAME_COMPONENT_LIMIT} 字元以上"
            )
    return None


def resolve_import_format(requested: str, architectures: list[str]) -> str:
    if requested not in ("auto", "safetensors", "gguf"):
        raise ValueError("匯入格式必須是 auto、safetensors 或 gguf")
    if requested == "auto":
        return "gguf" if GGUF_REQUIRED_ARCHITECTURES.intersection(architectures) else "safetensors"
    return requested


def projector_request_error(resolved_format: str, directory: Path) -> str | None:
    """Why a vision projector cannot be attached to this import, if it cannot."""
    if resolved_format != "gguf":
        return (
            "視覺 projector 只能搭配 GGUF 匯入路徑（由 WebUI 內建的 llama.cpp 轉換）；"
            "Safetensors 路徑是交給 Ollama 自行轉換，無法另外附加"
        )
    if not model_has_vision(directory):
        return "此模型的 config.json 沒有 vision_config，不是視覺語言模型，沒有 projector 可轉"
    return None


class RepoListingError(RuntimeError):
    """The Hugging Face repo listing could not be fetched."""


# llama.cpp's split naming (llama_split_path): <prefix>-00001-of-00003.gguf.
# llama-gguf-split --merge finds the other parts by this name, next to the first.
GGUF_SPLIT_NAME = re.compile(r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$")
# More parts than any real split; a name claiming more is not grouped.
GGUF_MAX_SPLIT_PARTS = 1000
# Name heuristics for files that are not runnable models. Only a label for the
# dropdown: the GGUF header decides after download (gguf_header_import_error).
GGUF_PROJECTOR_NAME = re.compile(r"mmproj|projector", re.IGNORECASE)
GGUF_ADAPTER_NAME = re.compile(r"(?:^|[-_.\s])(?:q?lora|adapter)(?:[-_.\s]|$)", re.IGNORECASE)


def gguf_file_name_error(name: str) -> str | None:
    """Why a repo path is unusable as a ready-made GGUF, if it is.

    The path comes from the repo listing (or the client) and is joined under
    outputs/.gguf/<output>/, so every segment has to be a plain name.
    """
    if not name.endswith(".gguf"):
        return "檔案必須是 .gguf"
    if any(ord(char) < 32 for char in name):
        return "GGUF 路徑不可包含控制字元"
    if name.startswith("/") or "\\" in name:
        return "GGUF 路徑必須是 repo 內的相對路徑，不可以 / 開頭或包含反斜線"
    if any(not segment or segment.startswith(".") for segment in name.split("/")):
        return "GGUF 路徑的每一段都必須是一般名稱（不可為空、. 、.. 或隱藏檔）"
    return None


def gguf_kind_from_name(name: str) -> str:
    """Guess from the file name whether a GGUF is a model, projector or adapter."""
    base = name.rsplit("/", 1)[-1]
    if GGUF_PROJECTOR_NAME.search(base):
        return "projector"
    if GGUF_ADAPTER_NAME.search(base):
        return "adapter"
    return "model"


def repo_gguf_entries(files: list[dict]) -> list[dict]:
    """Group a repo listing's GGUF files into the choices an import can offer.

    files holds {"name", "size"} per repo path. A split set
    (<prefix>-0000N-of-0000M.gguf in one folder) becomes one entry named after
    its first part, the only part a client may select; "missing" lists the part
    numbers the listing lacks, and such a set cannot be imported. Models come
    first, then projectors and adapters, each ordered by folder and name.
    """
    entries: list[dict] = []
    sets: dict[tuple[str, int], dict[int, dict]] = {}

    def part(file: dict) -> dict:
        # sha256 (Git LFS) is what tells two uploads of one path apart.
        return {"name": file["name"], "size": file["size"], "sha256": file.get("sha256")}

    for file in files:
        name = file["name"]
        if gguf_file_name_error(name):
            continue
        match = GGUF_SPLIT_NAME.match(name)
        if (
            match
            and 1 <= int(match["index"]) <= int(match["count"]) <= GGUF_MAX_SPLIT_PARTS
            and gguf_file_name_error(f"{match['prefix']}.gguf") is None
        ):
            sets.setdefault((match["prefix"], int(match["count"])), {})[int(match["index"])] = file
            continue
        entries.append(
            {
                "name": name,
                "display_name": name,
                "size": file["size"],
                "parts": [part(file)],
                "part_count": 1,
                "missing": [],
            }
        )
    for (prefix, count), found in sets.items():
        parts = [
            found.get(index) or {"name": f"{prefix}-{index:05d}-of-{count:05d}.gguf", "size": 0}
            for index in range(1, count + 1)
        ]
        entries.append(
            {
                "name": parts[0]["name"],
                "display_name": f"{prefix}.gguf",
                "size": sum(part["size"] for part in parts),
                "parts": [part(file) for file in parts],
                "part_count": count,
                "missing": [index for index in range(1, count + 1) if index not in found],
            }
        )
    kind_order = {"model": 0, "projector": 1, "adapter": 2}
    for entry in entries:
        entry["kind"] = gguf_kind_from_name(entry["display_name"])
        entry["directory"] = entry["display_name"].rpartition("/")[0]
    return sorted(
        entries,
        key=lambda entry: (
            kind_order[entry["kind"]],
            entry["directory"].lower(),
            entry["display_name"].lower(),
        ),
    )


def _lfs_sha256(sibling) -> str | None:
    lfs = getattr(sibling, "lfs", None)
    value = getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)
    return value if isinstance(value, str) and value else None


def fetch_repo_listing(
    repo_id: str, revision: str, token: str | bool | None = None
) -> tuple[str | None, list[dict]]:
    """A fresh listing of a Hugging Face repo: the commit revision resolved to,
    and every file with its size and, for Git LFS files (every GGUF of any
    size), the SHA-256 of its content."""
    try:
        info = HfApi().model_info(repo_id, revision=revision, token=token, files_metadata=True)
    except Exception as exc:  # noqa: BLE001 - any hub/network error means no listing
        raise RepoListingError(f"無法取得 Hugging Face repo 檔案清單：{exc}") from exc
    commit = getattr(info, "sha", None)
    return (commit if isinstance(commit, str) and commit else None), [
        {"name": sibling.rfilename, "size": sibling.size or 0, "sha256": _lfs_sha256(sibling)}
        for sibling in info.siblings or []
    ]


def fetch_repo_files(repo_id: str, revision: str, token: str | bool | None = None) -> list[dict]:
    """Every file in a Hugging Face repo with its size, from a fresh listing."""
    return fetch_repo_listing(repo_id, revision, token)[1]


def list_repo_gguf_files(repo_id: str, revision: str, token: str | bool | None = None) -> list[dict]:
    """The ready-made GGUF choices in a Hugging Face repo (see repo_gguf_entries)."""
    return repo_gguf_entries(fetch_repo_files(repo_id, revision, token))


def resolve_repo_gguf(entries: list[dict], selection: str) -> dict:
    """The listing entry a client's selection names, or ValueError if it is not importable."""
    error = gguf_file_name_error(selection)
    if error:
        raise ValueError(error)
    entry = next((entry for entry in entries if entry["name"] == selection), None)
    if entry is None:
        raise ValueError(
            f"repo 的檔案清單裡沒有可匯入的 GGUF「{selection}」；請重新整理清單後再選"
            "（分片的 GGUF 以第一個分片代表整組）"
        )
    if entry["missing"]:
        missing = "、".join(str(index) for index in entry["missing"][:10])
        if len(entry["missing"]) > 10:
            missing += f" 等 {len(entry['missing'])}"
        raise ValueError(
            f"{entry['display_name']} 的分片不完整：repo 缺少第 {missing} 個分片"
            f"（共 {entry['part_count']} 個），無法合併匯入"
        )
    return entry


def repo_gguf_local_path(directory: Path, name: str) -> Path:
    """Where a repo file downloads under directory; never outside it."""
    error = gguf_file_name_error(name)
    if error:
        raise ValueError(error)
    path = directory.joinpath(*name.split("/"))
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"GGUF 路徑超出下載目錄：{name}")
    return path


# Merged split sets live under <import dir>/.merged/, one folder per set. No
# repo file downloads there (a hidden segment is never listed), so a merge and
# a repo's own single-file X.gguf never share a path, and two sets sharing a
# prefix (different part counts) never share a folder.
MERGED_GGUF_DIR_NAME = ".merged"


def merged_gguf_path(directory: Path, first_part: str) -> Path:
    """Where a split set's merge lives: .merged/<prefix>-of-<count>/<name>.gguf.

    The file keeps the set's name without the split suffix, which is the name
    Ollama is given.
    """
    match = GGUF_SPLIT_NAME.match(first_part)
    if not match:
        raise ValueError(f"不是分片 GGUF 的檔名：{first_part}")
    prefix = match["prefix"]
    error = gguf_file_name_error(f"{prefix}.gguf")
    if error:
        raise ValueError(error)
    path = directory.joinpath(
        MERGED_GGUF_DIR_NAME,
        *f"{prefix}-of-{match['count']}".split("/"),
        f"{prefix.rsplit('/', 1)[-1]}.gguf",
    )
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"GGUF 路徑超出下載目錄：{first_part}")
    return path


def merge_record_path(merged: Path) -> Path:
    """The record next to a merged GGUF of which repo files it was merged from."""
    return merged.with_name(merged.name + ".merge.json")


def _part_identity(part: dict) -> dict:
    return {"name": part["name"], "size": part["size"], "sha256": part.get("sha256")}


def merge_record_matches(merged: Path, repo_id: str, parts: list[dict]) -> bool:
    """Whether merged is provably the merge of these listed parts.

    Its record has to name the same repo and the same parts with the same
    sizes and SHA-256, and the file has to be the size the merge wrote. No
    record, an unreadable one, or a part whose SHA-256 the listing does not
    give proves nothing.
    """
    if not parts or not all(part.get("sha256") for part in parts) or not merged.is_file():
        return False
    try:
        record = json.loads(merge_record_path(merged).read_text(encoding="utf-8"))
        return (
            record["repo_id"] == repo_id
            and record["parts"] == [_part_identity(part) for part in parts]
            and record["merged_size"] == merged.stat().st_size
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def directory_size(root: Path) -> int:
    """Bytes in the files under root (0 if it does not exist)."""
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def settled_size(directory: Path) -> int:
    """Bytes under a download directory, without huggingface_hub's .cache.

    .cache holds the .incomplete file a failed download resumes from, which
    the next attempt's progress should count as already done.
    """
    return directory_size(directory) - directory_size(directory / ".cache")


def repo_file_present(path: Path, size: int) -> bool:
    """Whether a repo file is already downloaded: there, and the listed size when known.

    hf_hub_download only moves a file into place once it is complete.
    """
    actual = file_size(path) if path.is_file() else 0
    return actual > 0 and (not size or actual == size)


def remove_files(paths: list[Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


def prune_empty_dirs(start: Path, root: Path) -> None:
    """Remove start and its parents up to and including root while they are empty."""
    root = root.resolve()
    current = start.resolve()
    while current == root or current.is_relative_to(root):
        try:
            current.rmdir()
        except OSError:
            return
        if current == root:
            return
        current = current.parent


def safetensors_repo_error(files: list[dict]) -> str | None:
    """Why downloading this repo as Safetensors cannot produce a model, if it cannot.

    The snapshot download takes every file the ignore patterns let through, and
    complete_safetensors_directory only looks at the repo root, so a repo whose
    weights sit in subfolders would download in full (hundreds of GB) and then
    fail. Say what the repo has instead, before anything is downloaded.
    """
    names = {file["name"] for file in files}
    if "model.safetensors" in names or "model.safetensors.index.json" in names:
        return None
    findings = []
    gguf = repo_gguf_entries(files)
    models = [entry for entry in gguf if entry["kind"] == "model" and not entry["missing"]]
    if models:
        split = sum(1 for entry in models if entry["part_count"] > 1)
        findings.append(
            f"repo 內有 {len(models)} 個現成的模型 GGUF"
            + (f"（其中 {split} 個是分片組，匯入時會下載後合併）" if split else "")
            + "，請在「現成 GGUF」選單選一個直接匯入"
        )
    elif gguf:
        findings.append(f"repo 內只有 {len(gguf)} 個 GGUF，但看起來都不是模型（視覺 projector、LoRA adapter 或分片不完整）")
    folders = sorted(
        {
            name.split("/", 1)[0]
            for name in names
            if "/" in name and name.endswith((".safetensors", "model.safetensors.index.json"))
        }
    )
    if folders:
        folder_bytes = sum(
            file["size"]
            for file in files
            if file["name"].split("/", 1)[0] in folders and file["name"].endswith(".safetensors")
        )
        findings.append(
            "Safetensors 權重只在子資料夾 "
            + "、".join(f"{folder}/" for folder in folders)
            + f"（共 {format_bytes(folder_bytes)}；不支援從子資料夾匯入）"
        )
    elif any(name.endswith(".safetensors") for name in names):
        findings.append("根目錄的 .safetensors 沒有 model.safetensors.index.json 可對應")
    if any(name.endswith((".bin", ".pt", ".pth")) for name in names) and not folders:
        findings.append("PyTorch .bin/.pt 權重不支援")
    if not findings:
        findings.append("repo 內找不到 Safetensors 權重或 GGUF 檔")
    return (
        "此 repo 根目錄沒有 model.safetensors 或 model.safetensors.index.json，"
        "無法下載 Safetensors 自行轉換，已在下載前停止。" + "；".join(findings) + "。"
    )


# GGUF metadata value types (ggml/include/gguf.h): fixed-size scalars by
# struct format, then string (8) and array (9).
_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_GGUF_STRING = 8
_GGUF_ARRAY = 9
# Keys read_gguf_metadata returns unless told otherwise: what the import
# needs to decide whether a file is a runnable model.
GGUF_IDENTITY_KEYS = frozenset(
    {"general.type", "general.architecture", "adapter.type", "split.count"}
)
# The metadata of a real model (tokenizer arrays included) is a few tens of MB;
# a header that runs on past this is not one the import can use.
GGUF_METADATA_LIMIT = 256 * 1024**2


def read_gguf_metadata(
    path: Path, keys: frozenset[str] = GGUF_IDENTITY_KEYS, limit: int = GGUF_METADATA_LIMIT
) -> dict:
    """The values of keys in a GGUF's metadata, reading only the header.

    Walks the key/value section and seeks past values it does not need (the
    tokenizer arrays), so a multi-GB file costs a few MB of reads at most.
    Raises ValueError for anything that is not a readable little-endian GGUF v2/v3.
    """
    result: dict = {}
    size = path.stat().st_size
    with path.open("rb") as handle:

        def read(count: int) -> bytes:
            data = handle.read(count)
            if len(data) != count:
                raise ValueError("GGUF header 不完整（檔案被截斷）")
            return data

        def unpack(fmt: str):
            return struct.unpack("<" + fmt, read(struct.calcsize(fmt)))[0]

        def skip(count: int) -> None:
            if count < 0 or handle.tell() + count > min(size, limit):
                raise ValueError("GGUF metadata 超出檔案或讀取上限")
            handle.seek(count, os.SEEK_CUR)

        def read_string(keep: bool) -> str | None:
            length = unpack("Q")
            if not keep or length > 64 * 1024:
                skip(length)
                return None
            return read(length).decode("utf-8", errors="replace")

        def read_value(value_type: int, keep: bool, depth: int = 0):
            if value_type in _GGUF_SCALARS:
                fmt = _GGUF_SCALARS[value_type]
                if keep:
                    return unpack(fmt)
                skip(struct.calcsize(fmt))
                return None
            if value_type == _GGUF_STRING:
                return read_string(keep)
            if value_type == _GGUF_ARRAY and depth < 4:
                element_type = unpack("I")
                count = unpack("Q")
                if element_type in _GGUF_SCALARS:
                    skip(count * struct.calcsize(_GGUF_SCALARS[element_type]))
                    return None
                for _ in range(count):
                    read_value(element_type, False, depth + 1)
                    if handle.tell() > limit:
                        raise ValueError("GGUF metadata 超出讀取上限")
                return None
            raise ValueError(f"GGUF metadata 含未知的值型別 {value_type}")

        if read(4) != b"GGUF":
            raise ValueError("不是 GGUF 檔（開頭不是 GGUF magic）")
        version = unpack("I")
        if version not in (2, 3):
            raise ValueError(f"不支援的 GGUF 版本 {version}（只支援 little-endian v2/v3）")
        unpack("Q")  # tensor count
        kv_count = unpack("Q")
        for _ in range(kv_count):
            key = read_string(True) or ""
            value_type = unpack("I")
            value = read_value(value_type, key in keys)
            if key in keys:
                result[key] = value
            if handle.tell() > limit:
                raise ValueError("GGUF metadata 超出讀取上限")
    return result


def gguf_header_import_error(metadata: dict, expected_parts: int = 1) -> str | None:
    """Why a GGUF with this metadata cannot be imported as an Ollama model, if it cannot.

    general.type is what llama.cpp's writers set ("model", "adapter",
    "mmproj", "imatrix"); projectors predating that key still say
    general.architecture = "clip", adapters adapter.type.
    """
    kind = metadata.get("general.type")
    if kind == "adapter" or metadata.get("adapter.type"):
        return (
            "這個 GGUF 的 header 宣告自己是 adapter（general.type = adapter），"
            "是 LoRA 等需要搭配基底模型的檔案，不是可以單獨執行的模型，已拒絕匯入。"
            "請改選模型檔；要套用 adapter 請用「LoRA 管理」。"
        )
    if kind == "mmproj" or metadata.get("general.architecture") == "clip":
        return (
            "這個 GGUF 的 header 宣告自己是視覺 projector（mmproj），"
            "不是可以單獨執行的模型，已拒絕匯入。請改選模型檔。"
        )
    if isinstance(kind, str) and kind and kind != "model":
        return f"這個 GGUF 的 header 宣告 general.type = {kind}，不是模型，已拒絕匯入。"
    count = metadata.get("split.count")
    if isinstance(count, int) and count > 1 and count != expected_parts:
        if expected_parts == 1:
            return (
                f"這個 GGUF 是 {count} 個分片中的一個（split.count = {count}），"
                "單獨一片無法載入；請改選整組分片或單一檔案的版本。"
            )
        return (
            f"分片數不符：檔名顯示共 {expected_parts} 個分片，header 的 split.count 卻是 {count}，"
            "無法合併。"
        )
    return None


def model_has_vision(directory: Path) -> bool:
    """Whether config.json describes a vision encoder (a VL model)."""
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    return isinstance(config.get("vision_config"), dict) and bool(config["vision_config"])


def projector_artifact_path(root: Path, output_name: str, outtype: str = "f16") -> Path:
    # One projector per output, shared by every quantization level: llama.cpp
    # writes the vision encoder in one float type (see projector_outtype)
    # regardless of the text model's quant.
    return root / GGUF_OUTPUT_DIR_NAME / output_name / f"{output_name}-mmproj-{outtype.upper()}.gguf"


def llama_cpp_revision(llama_cpp_dir: Path | None = None) -> str | None:
    """The llama.cpp commit this image converts with, if the image recorded it.

    The Dockerfile writes it to REVISION next to the converter. A llama.cpp
    set through LLAMA_CPP_DIR, or an image built before that, has none.
    """
    try:
        revision = ((llama_cpp_dir or LLAMA_CPP_DIR) / "REVISION").read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    return revision or None


def projector_record_path(projector: Path) -> Path:
    """The record next to a converted projector of which llama.cpp converted it.

    An output has one projector, so the name does not repeat the output's:
    renaming the output moves the folder and leaves the record valid.
    """
    return projector.with_name("mmproj.source.json")


def projector_record(projector: Path, revision: str) -> dict:
    return {"file": projector.name, "llama_cpp_revision": revision}


def projector_reuse_blocker(projector: Path, revision: str | None) -> str | None:
    """Why a projector converted earlier has to be converted again, if it has to.

    A newer llama.cpp can write a model's projector differently (Muse Glimmer
    1.5 got a projector type of its own), and Ollama then misreads the old
    file without any error. So a projector is only reused when this image's
    llama.cpp is the one that converted it. Without a recorded revision of
    this image there is nothing to compare, and the file is reused as before.
    """
    if revision is None:
        return None
    try:
        record = json.loads(projector_record_path(projector).read_text(encoding="utf-8"))
        # The folder has one record: it must be this file's.
        about_this_file = isinstance(record, dict) and record.get("file") == projector.name
        converted_by = record.get("llama_cpp_revision") if about_this_file else None
    except (OSError, ValueError):
        converted_by = None
    if converted_by == revision:
        return None
    if isinstance(converted_by, str) and converted_by:
        return f"由另一版 llama.cpp 轉出（{converted_by[:12]}，目前是 {revision[:12]}）"
    return f"沒有紀錄是哪一版 llama.cpp 轉出的（目前是 {revision[:12]}）"


def conversion_extra_args(source: Path, include_mtp: bool = False) -> list[str]:
    try:
        config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    text_config = config.get("text_config") or {}
    mtp_layers = text_config.get("mtp_num_hidden_layers", config.get("mtp_num_hidden_layers", 0))
    if isinstance(mtp_layers, int) and mtp_layers > 0 and not include_mtp:
        # A model saved through Transformers has lost the mtp.* head tensors
        # (Qwen4's class ignores mtp.* on load) while config.json keeps
        # advertising them; converting with MTP then yields a GGUF whose
        # block_count/nextn metadata reference tensors that do not exist
        # ("missing tensor 'blk.N.attn_norm.weight'"). So the head is left out
        # unless the import asks for it (include_mtp): then _ensure_gguf has
        # made sure the conversion source holds every mtp.* tensor, and Ollama
        # (0.40.21+ for Qwen4) drafts with it once the Modelfile sets
        # draft_num_predict.
        return ["--no-mtp"]
    return []


# Multi-token prediction (MTP): Qwen4 ships a draft head as mtp.* tensors,
# which Ollama uses for speculative decoding. It changes how fast tokens come
# out, never which tokens. Only Qwen4's layout has been checked against
# Ollama's own qwen4 models, so the option is offered for it alone.
MTP_ARCHITECTURES = frozenset({"Qwen4MoeForConditionalGeneration"})
# The Modelfile parameter that switches drafting on. Ollama's Modelfile
# reference: "embedded MTP tensors require setting this parameter"; its own
# qwen4 models carry 4.
MTP_DRAFT_PARAMETER = "draft_num_predict"
MTP_DRAFT_TOKENS = 4
# The file a head carried over from the base model is written to, in the
# conversion's staging view only. llama.cpp reads the files the index names,
# or without an index every "model*.safetensors".
MTP_WEIGHT_FILE = "model-mtp.safetensors"
SAFETENSORS_INDEX = "model.safetensors.index.json"
# How many "this output was made from that output" steps to follow looking
# for a base that still has its head.
MTP_BASE_DEPTH = 4
# Config values the mtp.* tensor shapes depend on (plus what makes the head
# belong to the same model). A base that differs in any of them has a head
# that does not fit the source.
MTP_SHAPE_KEYS = (
    "hidden_size", "vocab_size", "num_hidden_layers", "mtp_num_hidden_layers", "mtp",
    "mtp_use_dedicated_embeddings", "num_attention_heads", "num_key_value_heads", "head_dim",
    "num_experts", "moe_intermediate_size", "shared_expert_intermediate_size",
    "hc_count", "hc_lowrank", "indexer_n_heads", "indexer_head_dim", "quantization_config",
)
SAFETENSORS_HEADER_LIMIT = 100 * 1024**2
HF_REPO_ID = re.compile(r"[\w.-]+/[\w.-]+")
MTP_FORMAT_ERROR = (
    "帶入 MTP head 只適用 GGUF 匯入路徑（由 WebUI 內建的 llama.cpp 轉換）；"
    "Safetensors 路徑是交給 Ollama 自行轉換，無法另外帶入"
)


class MtpUnavailable(ValueError):
    """The MTP head cannot be brought into this import; code says why, for the UI."""

    def __init__(self, message: str, code: str = "base") -> None:
        super().__init__(message)
        self.code = code


@dataclass
class MtpTensor:
    name: str
    path: Path
    dtype: str
    shape: list[int]
    # Where the tensor's bytes start in path, and how many there are.
    offset: int
    size: int


@dataclass
class MtpPlan:
    # "source": the model's own weights hold the head; "base": it is copied
    # from the base model into the conversion's staging view.
    origin: str
    base: str | None = None
    found_by: str | None = None
    tensors: list[MtpTensor] = field(default_factory=list)
    # The base's files are not all on this machine yet: they are fetched when
    # the import runs, so what is known so far was checked from what is.
    pending: bool = False

    @property
    def size(self) -> int:
        return sum(tensor.size for tensor in self.tensors)


def read_model_config(directory: Path) -> dict:
    try:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def _flat_config(config: dict) -> dict:
    text_config = config.get("text_config")
    return {**config, **text_config} if isinstance(text_config, dict) else dict(config)


def mtp_scope_error(config: dict) -> str | None:
    """Why the MTP option does not apply to a model with this config.json, if it does not."""
    architectures = [value for value in config.get("architectures") or [] if isinstance(value, str)]
    if not MTP_ARCHITECTURES.intersection(architectures):
        return (
            f"帶入 MTP head 只支援 {'、'.join(sorted(MTP_ARCHITECTURES))}，"
            f"此模型是 {'、'.join(architectures) or '未知架構'}"
        )
    layers = _flat_config(config).get("mtp_num_hidden_layers", 0)
    if not isinstance(layers, int) or layers <= 0:
        return "此模型的 config.json 沒有宣告 MTP 層（mtp_num_hidden_layers），沒有 MTP head 可帶入"
    return None


def mtp_config_mismatch(source: dict, base: dict) -> list[str]:
    """The config values that differ between a source and the base its head would come from."""
    flat_source, flat_base = _flat_config(source), _flat_config(base)
    keys = ["architectures", *MTP_SHAPE_KEYS]
    return [key for key in keys if flat_source.get(key) != flat_base.get(key)]


def is_mtp_tensor_name(name: str) -> bool:
    # The names llama.cpp's Qwen converters treat as the head: language_model.
    # and a leading model. are dropped before they look for mtp.
    name = name.replace("language_model.", "")
    return name.removeprefix("model.").startswith("mtp.")


def read_safetensors_header(path: Path) -> tuple[int, dict]:
    """Where the data of a Safetensors file starts, and its tensor entries."""
    with path.open("rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path.name} 不是完整的 Safetensors 檔")
        length = int.from_bytes(raw, "little")
        if length > SAFETENSORS_HEADER_LIMIT:
            raise ValueError(f"{path.name} 的 Safetensors header 超過讀取上限")
        data = handle.read(length)
    if len(data) != length:
        raise ValueError(f"{path.name} 的 Safetensors header 不完整")
    header = json.loads(data)
    if not isinstance(header, dict):
        raise ValueError(f"{path.name} 的 Safetensors header 格式錯誤")
    header.pop("__metadata__", None)
    return 8 + length, header


def _mtp_tensors_in(path: Path, names: set[str] | None = None) -> list[MtpTensor]:
    start, header = read_safetensors_header(path)
    tensors = []
    for name, entry in header.items():
        if name in names if names is not None else is_mtp_tensor_name(name):
            begin, end = entry["data_offsets"]
            tensors.append(
                MtpTensor(name, path, entry["dtype"], list(entry["shape"]), start + begin, end - begin)
            )
    return tensors


def directory_mtp_tensors(directory: Path) -> list[MtpTensor]:
    """The mtp.* tensors a Safetensors model directory holds, read from the headers.

    With an index only the files it maps mtp.* names to are opened: llama.cpp
    reads no file the index does not name, and stops on a name the files lack.
    """
    try:
        index_path = directory / SAFETENSORS_INDEX
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            files = sorted({weight_map[name] for name in weight_map if is_mtp_tensor_name(name)})
        else:
            files = ["model.safetensors"] if (directory / "model.safetensors").is_file() else []
        tensors = []
        for name in files:
            if not isinstance(name, str) or Path(name).name != name:
                raise ValueError(f"index 內的檔名無效：{name!r}")
            tensors.extend(_mtp_tensors_in(directory / name))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise MtpUnavailable(f"無法讀取 {directory.name} 的權重 header：{exc}") from exc
    return sorted(tensors, key=lambda tensor: tensor.name)


def model_card_base(readme: Path) -> str | None:
    """The Hugging Face model ID a model card's front matter names as base_model, if one."""
    try:
        # Only the front matter is read: it ends long before 64 KiB.
        with readme.open("rb") as handle:
            text = handle.read(64 * 1024).decode("utf-8", errors="replace")
        match = re.match(r"---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)", text, re.DOTALL)
        metadata = yaml.safe_load(match.group(1)) if match else None
    except (OSError, yaml.YAMLError):  # no card, or a broken one: no base named
        return None
    if not isinstance(metadata, dict):
        return None
    value = metadata.get("base_model")
    if isinstance(value, list):
        value = value[0] if len(value) == 1 else None
    # Only Hub IDs: a card is someone else's text, so no local paths from it.
    if isinstance(value, str) and HF_REPO_ID.fullmatch(value.strip()):
        return value.strip()
    return None


def record_recency(record: dict) -> tuple[str, str]:
    """How recent a job, merge or upload record is for the output it names.

    Output names can be reused after a delete, so lookups by name let the
    newest record win. A record moved to another name by a rename of the
    output keeps its finished_at, so it counts from the rename instead
    (output_renamed_at): a stale record a deleted output left under the new
    name must not win. finished_at second keeps the order among the records
    one rename moved.
    """
    finished = str(record.get("finished_at") or "")
    return str(record.get("output_renamed_at") or finished), finished


def recorded_merge_base(data_dir: Path, output_name: str) -> tuple[str, str] | None:
    """The model a WebUI merge built output_name from, and which record says so.

    A LoRA merge records its base (an output name, a /models path or a Hub
    ID); a Heretic job exporting a merged model records the model it loaded.
    Output names can be reused after a delete, so the newest record wins
    (record_recency).
    """
    found: list[tuple[tuple[str, str], str, str]] = []

    def records(pattern: str):
        for path in data_dir.glob(pattern):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(record, dict) and record.get("status") == "completed":
                yield record

    for record in records("lora_tasks/*/task.json"):
        base = record.get("base_model")
        if record.get("operation") == "merge" and record.get("output_name") == output_name and isinstance(base, str):
            found.append((record_recency(record), base, "LoRA 合併紀錄"))
    for record in records("jobs/*/job.json"):
        request = record.get("request") if isinstance(record.get("request"), dict) else {}
        model = request.get("model")
        if (
            Path(str(record.get("output_directory") or "")).name == output_name
            and request.get("export_strategy", "merge") == "merge"
            and isinstance(model, str)
        ):
            found.append((record_recency(record), model, "Heretic 任務紀錄"))
    if not found:
        return None
    _, base, source = max(found)
    return base, source


def mtp_base_location(reference: str, output_dir: Path) -> tuple[str, Path | str] | None:
    """Where a recorded base model is: ("local", directory) or ("hf", repo ID)."""
    reference = reference.strip()
    if not reference:
        return None
    if reference.startswith("/"):
        path = Path(reference)
        # Records written in the container say /outputs/<name>.
        return "local", (output_dir / path.name) if path.parent == Path("/outputs") else path
    for prefix in ("./outputs/", "outputs/"):
        rest = reference[len(prefix):]
        if reference.startswith(prefix) and rest and "/" not in rest:
            return "local", output_dir / rest
    if "/" not in reference:
        return "local", output_dir / reference
    if HF_REPO_ID.fullmatch(reference):
        return "hf", reference
    return None


def write_mtp_safetensors(tensors: list[MtpTensor], target: Path) -> int:
    """Write tensors (names, dtypes, shapes and bytes unchanged) into one Safetensors file.

    Returns the file's size. The bytes are copied in file order, so a base
    on a hard disk is read front to back.
    """
    ordered = sorted(tensors, key=lambda tensor: (str(tensor.path), tensor.offset))
    header: dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    for tensor in ordered:
        header[tensor.name] = {
            "dtype": tensor.dtype,
            "shape": tensor.shape,
            "data_offsets": [offset, offset + tensor.size],
        }
        offset += tensor.size
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with target.open("wb") as output:
        output.write(len(encoded).to_bytes(8, "little"))
        output.write(encoded)
        for tensor in ordered:
            with tensor.path.open("rb") as source:
                source.seek(tensor.offset)
                remaining = tensor.size
                while remaining:
                    chunk = source.read(min(remaining, 16 * 1024 * 1024))
                    if not chunk:
                        raise RuntimeError(f"{tensor.path.name} 在 {tensor.name} 的資料處提早結束")
                    output.write(chunk)
                    remaining -= len(chunk)
    return 8 + len(encoded) + offset


def mtp_modelfile_options(modelfile: str, include_mtp: bool) -> dict:
    """The /api/create fields of a Modelfile, with drafting switched on for an MTP import.

    A draft_num_predict the user wrote (0 included, which turns drafting off)
    is kept as written.
    """
    options = parse_modelfile(modelfile)
    if include_mtp:
        options.setdefault("parameters", {}).setdefault(MTP_DRAFT_PARAMETER, MTP_DRAFT_TOKENS)
    return options


def llama_cpp_tools(llama_cpp_dir: Path | None = None) -> tuple[Path, Path]:
    llama_cpp_dir = llama_cpp_dir or LLAMA_CPP_DIR
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantizer_candidates = (
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize",
        Path("/usr/local/bin/llama-quantize"),
    )
    quantizer = next((path for path in quantizer_candidates if path.is_file()), quantizer_candidates[0])
    return converter, quantizer


def llama_gguf_split_tool(llama_cpp_dir: Path | None = None) -> Path:
    """llama.cpp's llama-gguf-split, which joins a split GGUF set into one file."""
    llama_cpp_dir = llama_cpp_dir or LLAMA_CPP_DIR
    candidates = (
        llama_cpp_dir / "build" / "bin" / "llama-gguf-split",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-gguf-split",
        Path("/usr/local/bin/llama-gguf-split"),
    )
    return next((path for path in candidates if path.is_file()), candidates[0])


def gguf_artifact_paths(
    root: Path, output_name: str, quantize: str | None, include_mtp: bool = False
) -> tuple[Path, Path]:
    directory = root / GGUF_OUTPUT_DIR_NAME / output_name
    # A GGUF with the MTP head has its own names, so an import never reuses
    # (or overwrites) a conversion made with the other setting.
    stem = f"{output_name}-MTP" if include_mtp else output_name
    bf16 = directory / f"{stem}-BF16.gguf"
    if quantize:
        final = directory / f"{stem}-{quantize.upper()}.gguf"
    else:
        final = bf16
    return bf16, final


def renamed_gguf_artifacts(old_name: str, new_name: str) -> dict[str, str]:
    """The file names an import gives an output's GGUFs, under old_name → under new_name.

    Exactly the names gguf_artifact_paths and projector_artifact_path can
    produce, so renaming an output keeps its conversions reusable; any other
    file in its .gguf/ folder (a GGUF downloaded from a repo, a merge of a
    split set) keeps its name.
    """
    names = {}
    root = Path()
    for include_mtp in (False, True):
        for quantize in (None, *QUANTIZED_SIZE_RATIOS):
            old_paths = gguf_artifact_paths(root, old_name, quantize, include_mtp)
            new_paths = gguf_artifact_paths(root, new_name, quantize, include_mtp)
            for old_path, new_path in zip(old_paths, new_paths):
                names[old_path.name] = new_path.name
    for outtype in PROJECTOR_OUTTYPES:
        old_projector = projector_artifact_path(root, old_name, outtype)
        names[old_projector.name] = projector_artifact_path(root, new_name, outtype).name
    return names


def normalize_extra_special_tokens(config: dict) -> tuple[dict, bool]:
    values = config.get("extra_special_tokens")
    if not isinstance(values, list):
        return config, False
    normalized = dict(config)
    mapped: dict[str, str] = {}
    for index, value in enumerate(values):
        if not isinstance(value, str):
            continue
        stem = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower() or f"extra_{index}"
        name = f"{stem}_token"
        while name in mapped:
            name = f"{stem}_{index}_token"
        mapped[name] = value
    normalized["extra_special_tokens"] = mapped
    return normalized, True


def importable_files(directory: Path) -> list[Path]:
    allowed_suffixes = {".json", ".safetensors", ".model", ".txt", ".jinja", ".tiktoken"}
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in allowed_suffixes
        and not path.name.startswith(".")
    )


def _parameter_value(value: str):
    lowered = value.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_modelfile(content: str) -> dict:
    """Parse the Modelfile directives supported by Ollama's create API."""
    if len(content.encode("utf-8")) > 64 * 1024:
        raise ValueError("Modelfile 不可超過 64 KiB")
    lines = content.splitlines()
    result: dict = {}
    parameters: dict = {}
    messages: list[dict[str, str]] = []
    index = 0

    def read_argument(initial: str, directive: str) -> str:
        nonlocal index
        initial = initial.strip()
        if not initial.startswith('"""'):
            return initial
        value = initial[3:]
        if '"""' in value:
            # A quoted last word can put four quotes next to each other.
            return value[:-3] if value.endswith('"""') else value.split('"""', 1)[0]
        chunks = [value] if value else []
        while index < len(lines):
            line = lines[index]
            index += 1
            if '"""' in line:
                chunks.append(line[:-3] if line.endswith('"""') else line.split('"""', 1)[0])
                return "\n".join(chunks)
            chunks.append(line)
        raise ValueError(f"{directive} 的三引號內容未結束")

    while index < len(lines):
        raw_line = lines[index]
        index += 1
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.match(r"^([A-Za-z]+)(?:\s+(.*))?$", stripped)
        if not match:
            raise ValueError(f"無法解析 Modelfile 第 {index} 行：{raw_line}")
        directive = match.group(1).upper()
        argument = match.group(2) or ""

        if directive == "FROM":
            if argument.strip() not in ("", "."):
                raise ValueError("匯入 output 時 FROM 必須是 .，來源由上方 Output 模型決定")
        elif directive == "PARAMETER":
            try:
                parts = shlex.split(argument)
            except ValueError as exc:
                raise ValueError(f"PARAMETER 格式錯誤：{exc}") from exc
            if len(parts) < 2:
                raise ValueError("PARAMETER 必須包含名稱和值")
            name, value = parts[0], " ".join(parts[1:])
            parsed = _parameter_value(value)
            if name == "stop":
                parameters.setdefault(name, []).append(parsed)
            else:
                parameters[name] = parsed
        elif directive in ("TEMPLATE", "SYSTEM", "LICENSE"):
            result[directive.lower()] = read_argument(argument, directive)
        elif directive in ("RENDERER", "PARSER"):
            value = argument.strip()
            if not value:
                raise ValueError(f"{directive} 必須指定名稱，例如 {directive} qwen3.5")
            result[directive.lower()] = value
        elif directive == "MESSAGE":
            role_and_content = argument.split(maxsplit=1)
            if len(role_and_content) != 2 or role_and_content[0] not in ("system", "user", "assistant"):
                raise ValueError("MESSAGE 格式必須是 MESSAGE <system|user|assistant> <內容>")
            messages.append(
                {"role": role_and_content[0], "content": read_argument(role_and_content[1], directive)}
            )
        elif directive in ("ADAPTER", "REQUIRES"):
            raise ValueError(f"目前從完整 output 匯入時不支援 {directive} 指令")
        else:
            raise ValueError(f"不支援的 Modelfile 指令：{directive}")

    if parameters:
        result["parameters"] = parameters
    if messages:
        result["messages"] = messages
    return result


@dataclass
class OllamaImport:
    id: str
    status: str
    output_name: str
    model_name: str
    base_url: str
    quantize: str | None
    created_at: str
    modelfile: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    current_file: str | None = None
    bytes_completed: int = 0
    bytes_total: int = 0
    error: str | None = None
    import_format: str = "auto"
    resolved_format: str = "safetensors"
    keep_intermediate: bool = False
    phase: str = "queued"
    artifact_path: str | None = None
    repo_id: str | None = None
    revision: str | None = None
    gguf_file: str | None = None
    # The repo files behind gguf_file as the server's listing resolved them
    # ({"name", "size"} each); more than one is a split set to merge.
    gguf_parts: list[dict] = field(default_factory=list)
    # The commit that listing resolved revision to: every part downloads from
    # it, so a repo re-uploaded meanwhile cannot mix two uploads in one set.
    gguf_commit: str | None = None
    attach_projector: bool = False
    # Convert with the MTP head (Qwen4's draft tensors) and switch Ollama's
    # draft decoding on; records from before the option load as False.
    include_mtp: bool = False
    independent_copy: bool = False


class OllamaClient:
    def __init__(self, base_url: str, timeout: int = 86_400) -> None:
        parsed = urlsplit(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Ollama API 位址必須是有效的 http 或 https URL")
        self.parsed = parsed
        self.timeout = timeout
        self.prefix = parsed.path.rstrip("/")

    def _connection(self):
        cls = http.client.HTTPSConnection if self.parsed.scheme == "https" else http.client.HTTPConnection
        return cls(self.parsed.hostname, self.parsed.port, timeout=self.timeout)

    def _path(self, path: str) -> str:
        return f"{self.prefix}{path}" or "/"

    def version(self) -> dict:
        return self._get_json("/api/version")

    def tags(self) -> dict:
        return self._get_json("/api/tags")

    def _get_json(self, path: str) -> dict:
        connection = self._connection()
        try:
            connection.request("GET", self._path(path))
            response = connection.getresponse()
            body = response.read()
            if response.status != 200:
                raise RuntimeError(f"Ollama API 回應 HTTP {response.status}: {body[:500].decode(errors='replace')}")
            return json.loads(body)
        finally:
            connection.close()

    def blob_exists(self, digest: str) -> bool:
        connection = self._connection()
        try:
            connection.request("HEAD", self._path(f"/api/blobs/{quote(digest, safe=':')}"))
            response = connection.getresponse()
            response.read()
            if response.status == 200:
                return True
            if response.status == 404:
                return False
            raise RuntimeError(f"檢查 Ollama blob 失敗：HTTP {response.status}")
        finally:
            connection.close()

    def upload_blob(self, path: Path, digest: str, progress) -> None:
        with path.open("rb") as handle:
            chunks = iter(lambda: handle.read(8 * 1024 * 1024), b"")
            self.upload_chunks(path.name, path.stat().st_size, digest, chunks, progress)

    def upload_chunks(self, name: str, size: int, digest: str, chunks, progress) -> None:
        connection = self._connection()
        try:
            connection.putrequest("POST", self._path(f"/api/blobs/{quote(digest, safe=':')}"))
            connection.putheader("Content-Type", "application/octet-stream")
            connection.putheader("Content-Length", str(size))
            connection.endheaders()
            sent = 0
            for chunk in chunks:
                connection.send(chunk)
                sent += len(chunk)
                progress(sent, size)
            if sent != size:
                raise RuntimeError(f"上傳期間 {name} 的大小已變更")
            response = connection.getresponse()
            body = response.read()
            if response.status not in (200, 201):
                raise RuntimeError(
                    f"上傳 {name} 失敗，HTTP {response.status}: {body[:500].decode(errors='replace')}"
                )
        finally:
            connection.close()

    def create(
        self,
        model_name: str,
        files: dict[str, str],
        quantize: str | None,
        modelfile_options: dict | None = None,
        *,
        from_model: str | None = None,
        adapters: dict[str, str] | None = None,
    ) -> dict:
        payload: dict = {"model": model_name, "files": files, "stream": False}
        if from_model:
            payload["from"] = from_model
        if adapters:
            payload["adapters"] = adapters
        if quantize:
            payload["quantize"] = quantize
        if modelfile_options:
            payload.update(modelfile_options)
        body = json.dumps(payload).encode()
        connection = self._connection()
        try:
            connection.request(
                "POST",
                self._path("/api/create"),
                body=body,
                headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
            )
            response = connection.getresponse()
            content = response.read()
            if response.status != 200:
                raise RuntimeError(
                    f"建立 Ollama model 失敗，HTTP {response.status}: {content[:1000].decode(errors='replace')}"
                )
            return json.loads(content)
        finally:
            connection.close()


class OllamaImportManager:
    # Weight formats the GGUF pipeline cannot use; skipping them can save
    # tens of GB on repos that ship pytorch/gguf duplicates of the weights.
    HF_IGNORE_PATTERNS = (
        "*.bin", "*.pt", "*.pth", "*.gguf", "*.onnx", "*.msgpack", "*.h5",
        "original/*", "consolidated*",
    )

    def __init__(self, output_dir: Path, data_dir: Path) -> None:
        self.output_dir = output_dir
        # Where the job and LoRA-merge records live, which say what a merged
        # output was built from (recorded_merge_base).
        self.records_dir = data_dir
        self.data_dir = data_dir / "ollama_imports"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.stop = TaskStop(self.lock)
        self.current: OllamaImport | None = None
        self._load_latest()

    def _load_latest(self) -> None:
        metadata = sorted(self.data_dir.glob("*/import.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        if not metadata:
            return
        try:
            item = OllamaImport(**json.loads(metadata[0].read_text(encoding="utf-8")))
            if item.status in ("queued", "running"):
                item.status = "failed"
                item.phase = "failed"
                item.finished_at = utc_now()
                item.error = "Web 服務重啟，匯入程序已中斷，請重新執行。"
                self.current = item
                self._persist(item)
            else:
                self.current = item
        except (OSError, ValueError, TypeError):
            pass

    def _directory(self, import_id: str) -> Path:
        return self.data_dir / import_id

    def _persist(self, item: OllamaImport) -> None:
        directory = self._directory(item.id)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / "import.json.tmp"
        temporary.write_text(json.dumps(asdict(item), ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(directory / "import.json")

    def _log(self, item: OllamaImport, message: str) -> None:
        with self.lock:
            with (self._directory(item.id) / "run.log").open("a", encoding="utf-8") as handle:
                handle.write(message.rstrip() + "\n")
            self._persist(item)

    def list_outputs(self) -> list[dict]:
        results = []
        for directory in sorted(self.output_dir.iterdir()) if self.output_dir.exists() else []:
            if complete_safetensors_directory(directory):
                files = importable_files(directory)
                independent = (directory / INDEPENDENT_COPY_MARKER).is_file()
                results.append(
                    {
                        "name": directory.name,
                        "size": sum(path.stat().st_size for path in files),
                        "file_count": len(files),
                        "architectures": model_architectures(directory),
                        "independent_copy": independent,
                        "recommended_format": "gguf" if independent else resolve_import_format(
                            "auto", model_architectures(directory)
                        ),
                        "has_vision": model_has_vision(directory),
                        "system_directive": saved_system(directory),
                        "mtp": self.mtp_status(directory, directory.name),
                    }
                )
        return results

    def gguf_tools_available(self) -> bool:
        converter, quantizer = llama_cpp_tools()
        if not converter.is_file() or not quantizer.is_file():
            return False
        try:
            result = subprocess.run(
                [str(quantizer), "--help"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
            # llama-quantize has no --help flag: it prints usage and exits 1.
            # Both 0 and 1 prove the binary executes; loader/arch failures
            # surface as OSError or exit codes >= 126.
            return result.returncode in (0, 1)
        except (OSError, subprocess.TimeoutExpired):
            return False

    def gguf_split_available(self) -> bool:
        """Whether llama-gguf-split runs here, so split GGUF sets can be merged.

        Images built before the tool was added lack it; the UI marks split
        sets as needing a rebuild and start_from_hf refuses them.
        """
        tool = llama_gguf_split_tool()
        if not tool.is_file() or not os.access(tool, os.X_OK):
            return False
        try:
            result = subprocess.run(
                [str(tool), "--help"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
            # --help prints usage and exits 0 (no arguments exits 1); as with
            # llama-quantize, codes >= 126 or OSError mean it cannot run.
            return result.returncode in (0, 1)
        except (OSError, subprocess.TimeoutExpired):
            return False

    def delete_output(self, output_name: str) -> dict:
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,160}", output_name):
            raise ValueError("無效的 output 名稱")
        with self.lock:
            if (
                self.current
                and self.current.status in ("queued", "running")
                and self.current.output_name == output_name
            ):
                raise RuntimeError("此模型正在匯入 Ollama，無法刪除")
            source = (self.output_dir / output_name).resolve()
            if (
                source.parent != self.output_dir.resolve()
                or source.name == GGUF_OUTPUT_DIR_NAME
                or not complete_safetensors_directory(source)
            ):
                raise ValueError("找不到可刪除的完整 output 模型")
            gguf = (self.output_dir / GGUF_OUTPUT_DIR_NAME / output_name).resolve()
            gguf_root = (self.output_dir / GGUF_OUTPUT_DIR_NAME).resolve()

            def size(directory: Path) -> int:
                return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())

            deleted_bytes = size(source)
            if gguf.parent == gguf_root and gguf.is_dir():
                deleted_bytes += size(gguf)
                shutil.rmtree(gguf)
            shutil.rmtree(source)
            return {"output_name": output_name, "deleted_bytes": deleted_bytes}

    def start(
        self,
        output_name: str,
        model_name: str,
        base_url: str,
        quantize: str | None,
        modelfile: str,
        import_format: str = "auto",
        keep_intermediate: bool = False,
        attach_projector: bool = False,
        include_mtp: bool = False,
        hf_token: str | None = None,
        use_saved_system: bool = True,
    ) -> OllamaImport:
        with self.lock:
            if self.current and self.current.status in ("queued", "running"):
                raise RuntimeError("已有 Ollama 匯入任務正在執行")
            directory = (self.output_dir / output_name).resolve()
            if directory.parent != self.output_dir.resolve() or not complete_safetensors_directory(directory):
                raise ValueError("找不到完整的輸出模型")
            files = importable_files(directory)
            parsed = parse_modelfile(modelfile)
            if use_saved_system and "system" not in parsed:
                directive = saved_system(directory)
                if directive:
                    modelfile = modelfile.rstrip() + "\n\n" + directive
                    parse_modelfile(modelfile)
            resolved_format = resolve_import_format(import_format, model_architectures(directory))
            independent = (directory / INDEPENDENT_COPY_MARKER).is_file()
            if independent:
                if import_format == "safetensors":
                    raise ValueError("獨立副本需透過 GGUF 匯入，才能確保 Ollama 不共用權重")
                resolved_format = "gguf"
            error = quantize_format_error(quantize, resolved_format)
            if error:
                raise ValueError(error)
            if attach_projector:
                error = projector_request_error(resolved_format, directory)
                if error:
                    raise ValueError(error)
            if include_mtp:
                if resolved_format != "gguf":
                    raise ValueError(MTP_FORMAT_ERROR)
                # Everything that can be told from this machine alone, before
                # anything starts: the architecture, where the head comes from,
                # and that the base fits. A base still to be downloaded is
                # checked again, fully, before the conversion.
                self.mtp_plan(directory, output_name)
            item = OllamaImport(
                id=uuid.uuid4().hex[:12],
                status="queued",
                output_name=output_name,
                model_name=model_name,
                base_url=base_url.rstrip("/"),
                quantize=quantize,
                created_at=utc_now(),
                modelfile=modelfile,
                bytes_total=(
                    sum(path.stat().st_size for path in files)
                    if resolved_format == "safetensors"
                    else 0
                ),
                import_format=import_format,
                resolved_format=resolved_format,
                keep_intermediate=keep_intermediate,
                attach_projector=attach_projector,
                include_mtp=include_mtp,
                independent_copy=independent,
            )
            self.current = item
            self._persist(item)
            # The token only reaches a base model download for the MTP head.
            args = (item.id, hf_token) if include_mtp else (item.id,)
            threading.Thread(target=self._run, args=args, daemon=True).start()
            return item

    def start_from_hf(
        self,
        repo_id: str,
        revision: str,
        model_name: str,
        base_url: str,
        quantize: str | None,
        modelfile: str,
        import_format: str = "auto",
        keep_intermediate: bool = False,
        hf_token: str | None = None,
        gguf_file: str | None = None,
        attach_projector: bool = False,
        include_mtp: bool = False,
    ) -> OllamaImport:
        repo_id = repo_id.strip()
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
            raise ValueError("Hugging Face repo ID 格式應為 organization/repository")
        revision = (revision or "main").strip() or "main"
        if gguf_file is not None:
            gguf_file = gguf_file.strip()
            error = gguf_file_name_error(gguf_file)
            if error:
                raise ValueError(error)
            if attach_projector:
                raise ValueError(
                    "現成 GGUF 沒有可轉換的視覺權重，無法附加 projector；"
                    "請改下載 Safetensors 自行轉換，或選一個 repo 內的 mmproj 檔另行匯入"
                )
            if include_mtp:
                raise ValueError(
                    "現成 GGUF 已經轉換完成，無法另外帶入 MTP head；"
                    "請改下載 Safetensors 自行轉換"
                )
        if include_mtp and import_format == "safetensors":
            raise ValueError(MTP_FORMAT_ERROR)
        # A ready-made GGUF ignores the quantization; "auto" is only resolved
        # after the download, where _run checks it again.
        if gguf_file is None and import_format == "gguf":
            error = quantize_format_error(quantize, "gguf")
            if error:
                raise ValueError(error)
        with self.lock:
            if self.current and self.current.status in ("queued", "running"):
                raise RuntimeError("已有 Ollama 匯入任務正在執行")
            parse_modelfile(modelfile)
            resolve_import_format(import_format, [])
            output_name = repo_id.replace("/", "--")
            directory = self.output_dir / output_name
            # A repo GGUF downloads under .gguf/<name>/ and never creates a
            # safetensors output, so the completeness rule does not apply.
            if gguf_file is None and directory.exists() and not complete_safetensors_directory(directory):
                raise RuntimeError(
                    f"outputs/{output_name} 已存在但不完整，請先在模型清單刪除它再重新下載"
                )
        # Checked against a fresh listing, outside the lock (it is a network
        # call): the client's file name only picks an entry the server found
        # itself, and a Safetensors download that cannot work stops here.
        parts: list[dict] = []
        commit: str | None = None
        if gguf_file is not None:
            commit, files = fetch_repo_listing(repo_id, revision, hf_token)
            entry = resolve_repo_gguf(repo_gguf_entries(files), gguf_file)
            parts = entry["parts"]
            if len(parts) > 1 and not self.gguf_split_available():
                raise RuntimeError(
                    f"{entry['display_name']} 分成 {len(parts)} 個分片，要用 llama-gguf-split 合併後才能匯入，"
                    "但目前的 WebUI image 沒有可執行的 llama-gguf-split。"
                    "請重建 image（docker compose up --build -d）後再匯入，或改選單一檔案的 GGUF。"
                )
        elif not complete_safetensors_directory(directory):
            error = safetensors_repo_error(fetch_repo_files(repo_id, revision, hf_token))
            if error:
                raise ValueError(error)
        if include_mtp:
            # Before the download: from the repo's config, index and model
            # card (or the earlier download's files), never its weights.
            status = self.repo_mtp_status(repo_id, revision, hf_token)
            if not status["available"]:
                raise ValueError(status["detail"])
        with self.lock:
            if self.current and self.current.status in ("queued", "running"):
                raise RuntimeError("已有 Ollama 匯入任務正在執行")
            item = OllamaImport(
                id=uuid.uuid4().hex[:12],
                status="queued",
                output_name=output_name,
                model_name=model_name,
                base_url=base_url.rstrip("/"),
                # A pre-built GGUF is already quantized; there is nothing to re-quantize.
                quantize=None if gguf_file else quantize,
                created_at=utc_now(),
                modelfile=modelfile,
                import_format="gguf" if gguf_file else import_format,
                resolved_format="gguf" if gguf_file else "safetensors",
                keep_intermediate=keep_intermediate,
                repo_id=repo_id,
                revision=revision,
                gguf_file=gguf_file,
                gguf_parts=parts,
                gguf_commit=commit,
                attach_projector=attach_projector,
                include_mtp=include_mtp,
            )
            self.current = item
            self._persist(item)
            threading.Thread(target=self._run, args=(item.id, hf_token), daemon=True).start()
            return item

    def _mtp_references(self, output_name: str, directory: Path) -> list[tuple[str, str]]:
        """Where an output's base model may be, most reliable first, with where each came from.

        The WebUI's own record of the merge that built the output says exactly
        which model it loaded; a model card's base_model is the publisher's
        word for it, so it only comes after.
        """
        references = []
        recorded = recorded_merge_base(self.records_dir, output_name)
        if recorded:
            references.append(recorded)
        card = model_card_base(directory / "README.md")
        if card and all(card != reference for reference, _ in references):
            references.append((card, "模型卡（README.md）的 base_model"))
        return references

    def mtp_base_outputs(self, output_name: str) -> set[str]:
        """The saved models an MTP import of output_name may take the head from.

        Every output its references lead to, followed as far as mtp_plan
        follows them, whether or not that one would be the base used.
        """
        found: set[str] = set()
        pending = [(output_name, 0)]
        while pending:
            name, depth = pending.pop()
            for reference, _ in self._mtp_references(name, self.output_dir / name):
                location = mtp_base_location(reference, self.output_dir)
                if location is None or location[0] != "local":
                    continue
                base = Path(location[1])
                if base.parent.resolve() != self.output_dir.resolve() or base.name in found | {output_name}:
                    continue
                found.add(base.name)
                if depth < MTP_BASE_DEPTH:
                    pending.append((base.name, depth + 1))
        return found

    def mtp_plan(
        self,
        directory: Path,
        output_name: str,
        *,
        hf_token: str | None = None,
        fetch: str = "none",
        item: OllamaImport | None = None,
    ) -> MtpPlan:
        """Where the MTP head of an import of directory comes from; MtpUnavailable says why none can.

        fetch "none" looks at this machine only: a Hub base whose files are
        not cached comes back pending. "metadata" fetches a Hub base's config
        and index; "weights" (with an item to report to) also downloads the
        base shards that hold mtp.*, and only those.
        """
        config = read_model_config(directory)
        error = mtp_scope_error(config)
        if error:
            raise MtpUnavailable(error, "architecture")
        own = directory_mtp_tensors(directory)
        if own:
            return MtpPlan("source", tensors=own)
        references = self._mtp_references(output_name, directory)
        if not references:
            raise MtpUnavailable(
                f"{directory.name} 的權重沒有 mtp.* 張量，也找不到它的基底模型"
                "（沒有 WebUI 的合併或任務紀錄，模型卡也沒有 base_model）",
                "no_base",
            )
        problems = []
        for reference, found_by in references:
            try:
                return self._mtp_from_reference(
                    reference, found_by, config, hf_token, fetch, item, 0, {output_name}
                )
            except MtpUnavailable as exc:
                problems.append(f"{found_by}指向的 {reference}：{exc}")
        raise MtpUnavailable(
            f"{directory.name} 的權重沒有 mtp.* 張量，基底模型也無法提供：" + "；".join(problems)
        )

    def _mtp_from_reference(
        self,
        reference: str,
        found_by: str,
        config: dict,
        hf_token: str | None,
        fetch: str,
        item: OllamaImport | None,
        depth: int,
        seen: set[str],
    ) -> MtpPlan:
        location = mtp_base_location(reference, self.output_dir)
        if location is None:
            raise MtpUnavailable("無法辨識的模型位置")
        kind, value = location
        if kind == "hf":
            return self._hub_mtp_plan(str(value), found_by, config, hf_token, fetch, item)
        base = Path(value)
        if not complete_safetensors_directory(base):
            raise MtpUnavailable("找不到這個模型，或它的 Safetensors 權重不完整")
        mismatch = mtp_config_mismatch(config, read_model_config(base))
        if mismatch:
            raise MtpUnavailable(f"與此模型的 config 不符（{'、'.join(mismatch)}），它的 MTP head 不適用")
        in_outputs = base.resolve().parent == self.output_dir.resolve()
        label = f"outputs/{base.name}" if in_outputs else str(base)
        tensors = directory_mtp_tensors(base)
        if tensors:
            return MtpPlan("base", base=label, found_by=found_by, tensors=tensors)
        # An output that lost its head as well: follow what it was made from.
        problems = []
        if in_outputs and depth < MTP_BASE_DEPTH and base.name not in seen:
            for next_reference, next_found_by in self._mtp_references(base.name, base):
                try:
                    return self._mtp_from_reference(
                        next_reference, f"{found_by} → {label} 的{next_found_by}", config,
                        hf_token, fetch, item, depth + 1, seen | {base.name},
                    )
                except MtpUnavailable as exc:
                    problems.append(f"{next_reference}：{exc}")
        raise MtpUnavailable(
            "這個模型的權重同樣沒有 mtp.* 張量" + (f"（再往上找：{'；'.join(problems)}）" if problems else "")
        )

    def _hub_file(
        self, repo_id: str, filename: str, revision: str | None, hf_token: str | None, fetch: bool,
        code: str = "base",
    ) -> Path | None:
        """A Hub file from the huggingface_hub cache, fetched when allowed; None if neither."""
        try:
            return Path(
                hf_hub_download(repo_id, filename, revision=revision, token=hf_token, local_files_only=True)
            )
        except Exception:  # noqa: BLE001 - not cached (or no cache at all)
            if not fetch:
                return None
        try:
            return Path(hf_hub_download(repo_id, filename, revision=revision, token=hf_token))
        except Exception as exc:  # noqa: BLE001 - any hub/network error
            raise MtpUnavailable(f"無法從 Hugging Face 取得 {repo_id} 的 {filename}：{exc}", code) from exc

    def _hub_mtp_plan(
        self,
        repo_id: str,
        found_by: str,
        config: dict,
        hf_token: str | None,
        fetch: str,
        item: OllamaImport | None,
    ) -> MtpPlan:
        """The head of a Hugging Face base: cached files first, then only what holds mtp.*."""
        config_path = self._hub_file(repo_id, "config.json", None, hf_token, fetch != "none")
        if config_path is None:
            return MtpPlan("base", base=repo_id, found_by=found_by, pending=True)
        mismatch = mtp_config_mismatch(config, read_model_config(config_path.parent))
        if mismatch:
            raise MtpUnavailable(f"與此模型的 config 不符（{'、'.join(mismatch)}），它的 MTP head 不適用")
        # Every later file comes from the commit the config came from.
        commit = config_path.parent.name
        index_path = self._hub_file(repo_id, SAFETENSORS_INDEX, commit, hf_token, fetch != "none")
        if index_path is None:
            return MtpPlan("base", base=repo_id, found_by=found_by, pending=True)
        try:
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            shard_of = {name: weight_map[name] for name in weight_map if is_mtp_tensor_name(name)}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise MtpUnavailable(f"無法解析 {SAFETENSORS_INDEX}：{exc}") from exc
        if not shard_of:
            raise MtpUnavailable("這個模型的權重沒有 mtp.* 張量")
        shards = sorted(set(shard_of.values()))
        if any(not isinstance(shard, str) or Path(shard).name != shard for shard in shards):
            raise MtpUnavailable(f"{SAFETENSORS_INDEX} 內的檔名無效")
        paths = {shard: self._hub_file(repo_id, shard, commit, hf_token, False) for shard in shards}
        missing = [shard for shard, path in paths.items() if path is None]
        if missing:
            if fetch != "weights" or item is None:
                return MtpPlan("base", base=repo_id, found_by=found_by, pending=True)
            paths.update(self._download_mtp_shards(item, repo_id, commit, missing, hf_token, config_path.parent))
        tensors = []
        for shard in shards:
            wanted = {name for name, holder in shard_of.items() if holder == shard}
            try:
                found = _mtp_tensors_in(paths[shard], wanted)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise MtpUnavailable(f"無法讀取 {shard} 的 header：{exc}") from exc
            if len(found) != len(wanted):
                raise MtpUnavailable(f"{shard} 缺少 index 所列的 mtp.* 張量")
            tensors.extend(found)
        return MtpPlan(
            "base", base=repo_id, found_by=found_by, tensors=sorted(tensors, key=lambda tensor: tensor.name)
        )

    def _download_mtp_shards(
        self,
        item: OllamaImport,
        repo_id: str,
        commit: str,
        shards: list[str],
        hf_token: str | None,
        cache_path: Path,
    ) -> dict[str, Path]:
        """Download the base shards that hold mtp.* into the Hugging Face cache."""
        try:
            sizes = {file["name"]: file["size"] for file in fetch_repo_files(repo_id, commit, hf_token)}
        except RepoListingError:  # the sizes only feed the space check and progress
            sizes = {}
        total = sum(sizes.get(shard, 0) for shard in shards)
        free = shutil.disk_usage(cache_path).free
        if total and free < int(total * 1.05):
            raise RuntimeError(
                f"下載 MTP 基底分片的空間不足：{len(shards)} 個分片約需 {format_bytes(int(total * 1.05))}，"
                f"Hugging Face 快取所在磁碟只有 {format_bytes(free)} 可用。"
            )
        self._set_phase(item, "downloading")
        with self.lock:
            item.bytes_total = total
            item.bytes_completed = 0
            self._persist(item)
        self._log(
            item,
            f"MTP head 所在的基底分片不在本機快取，從 Hugging Face 下載 {len(shards)} 個分片：{repo_id}"
            + (f"（{format_bytes(total)}）" if total else ""),
        )
        paths = {}
        done = 0
        for index, shard in enumerate(shards, start=1):
            self._log(
                item,
                f"下載基底分片 {index}/{len(shards)}：{shard}"
                + (f"（{format_bytes(sizes[shard])}）" if sizes.get(shard) else ""),
            )
            try:
                path = Path(hf_hub_download(repo_id, shard, revision=commit, token=hf_token))
            except Exception as exc:  # noqa: BLE001 - any hub/network error
                raise MtpUnavailable(f"下載 {repo_id} 的 {shard} 失敗：{exc}") from exc
            paths[shard] = path
            done += sizes.get(shard) or file_size(path)
            with self.lock:
                item.bytes_completed = min(done, total) if total else done
                self._persist(item)
        self._log(item, "基底分片下載完成（存於 Hugging Face 快取，之後的匯入可直接使用）")
        with self.lock:  # the conversion that follows reports no byte progress
            item.bytes_total = 0
            item.bytes_completed = 0
            self._persist(item)
        return paths

    @staticmethod
    def _mtp_status(plan: MtpPlan) -> dict:
        return {
            "available": True,
            "code": None,
            "detail": None,
            "origin": plan.origin,
            "base": plan.base,
            "found_by": plan.found_by,
            "tensors": len(plan.tensors),
            "size": plan.size,
            "pending": plan.pending,
        }

    def mtp_status(self, directory: Path, output_name: str) -> dict:
        """Whether an import of this output can bring in the MTP head, for the form.

        Looks at this machine only (no network): a Hub base not cached yet is
        reported as available but pending, and checked in full at import time.
        """
        try:
            return self._mtp_status(self.mtp_plan(directory, output_name))
        except MtpUnavailable as exc:
            return {"available": False, "code": exc.code, "detail": str(exc)}

    def repo_mtp_status(self, repo_id: str, revision: str, hf_token: str | None) -> dict:
        """mtp_status for a Hugging Face repo to download, from its config, index and model card."""
        directory = self.output_dir / repo_id.replace("/", "--")
        if complete_safetensors_directory(directory):
            return self.mtp_status(directory, directory.name)
        try:
            return self._mtp_status(self._remote_mtp_plan(repo_id, revision, hf_token))
        except MtpUnavailable as exc:
            return {"available": False, "code": exc.code, "detail": str(exc)}

    def _remote_mtp_plan(self, repo_id: str, revision: str, hf_token: str | None) -> MtpPlan:
        config_path = self._hub_file(repo_id, "config.json", revision, hf_token, True, "remote")
        assert config_path is not None
        config = read_model_config(config_path.parent)
        error = mtp_scope_error(config)
        if error:
            raise MtpUnavailable(error, "architecture")
        commit = config_path.parent.name
        try:
            index_path = Path(hf_hub_download(repo_id, SAFETENSORS_INDEX, revision=commit, token=hf_token))
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        except LocalEntryNotFoundError as exc:  # offline: unknown, not absent
            raise MtpUnavailable(f"無法取得 {repo_id} 的 {SAFETENSORS_INDEX}：{exc}", "remote") from exc
        except EntryNotFoundError:  # a single model.safetensors: no index to read names from
            weight_map = {}
        except Exception as exc:  # noqa: BLE001 - any hub/network or parse error
            raise MtpUnavailable(f"無法取得 {repo_id} 的 {SAFETENSORS_INDEX}：{exc}", "remote") from exc
        if any(is_mtp_tensor_name(name) for name in weight_map):
            # Its own head; the downloaded headers are checked before converting.
            return MtpPlan("source", pending=True)
        try:
            base = model_card_base(Path(hf_hub_download(repo_id, "README.md", revision=commit, token=hf_token)))
        except Exception:  # noqa: BLE001 - no card, or none reachable: no base named
            base = None
        if base is None or base == repo_id:
            raise MtpUnavailable(
                f"{repo_id} 的權重沒有 mtp.* 張量，模型卡也沒有可用的 base_model，找不到基底模型", "no_base"
            )
        return self._hub_mtp_plan(base, "模型卡（README.md）的 base_model", config, hf_token, "metadata", None)

    def _prepare_mtp(self, item: OllamaImport, source: Path, hf_token: str | None) -> MtpPlan:
        """Settle where the head comes from, downloading base shards if needed, or stop the import."""
        try:
            plan = self.mtp_plan(source, item.output_name, hf_token=hf_token, fetch="weights", item=item)
        except MtpUnavailable as exc:
            raise RuntimeError(f"無法帶入 MTP head：{exc}") from exc
        if plan.origin == "source":
            self._log(
                item,
                f"MTP head：會帶入。此模型的權重已有 {len(plan.tensors)} 個 mtp.* 張量（{format_bytes(plan.size)}），"
                "轉換時一併寫進 GGUF（轉換器預設就會帶入，所以指令不需要額外參數）",
            )
        else:
            self._log(
                item,
                f"MTP head：此模型的權重沒有 mtp.* 張量，改從基底模型 {plan.base}（依{plan.found_by}）"
                f"帶入 {len(plan.tensors)} 個張量（{format_bytes(plan.size)}）；"
                "只複製到轉換用的暫存視圖，原始 output 不會被修改",
            )
        return plan

    def _ensure_download(self, item: OllamaImport, directory: Path, hf_token: str | None) -> None:
        if complete_safetensors_directory(directory):
            self._log(item, f"沿用既有下載：{directory.name}")
            return
        self._set_phase(item, "downloading")
        ignore = list(self.HF_IGNORE_PATTERNS)
        try:
            files = fetch_repo_files(item.repo_id, item.revision, hf_token)
        except RepoListingError:  # the total is cosmetic; snapshot_download reports real errors
            files = None
        if files is not None:
            # start_from_hf has already refused such a repo; this keeps any
            # other route into the download from fetching it all to fail after.
            error = safetensors_repo_error(files)
            if error:
                raise RuntimeError(error)
            total = sum(
                file["size"]
                for file in files
                if not any(fnmatch.fnmatch(file["name"], pattern) for pattern in ignore)
            )
            with self.lock:
                item.bytes_total = total
                item.bytes_completed = 0
                self._persist(item)

        # Staging keyed by output name (not import id) so a failed download
        # resumes from the partial files on retry.
        staging = self.output_dir / f".download-{item.output_name}"
        self._log(item, f"從 Hugging Face 下載：{item.repo_id}@{item.revision}")

        with self._download_progress(item, staging):
            snapshot_download(
                repo_id=item.repo_id,
                revision=item.revision,
                token=hf_token,
                local_dir=staging,
                ignore_patterns=ignore,
            )
        if not complete_safetensors_directory(staging):
            raise RuntimeError(
                "下載完成但缺少完整的 Safetensors 權重——"
                "此 repo 可能不是 safetensors 格式的模型（GGUF/pytorch-only repo 不支援）"
            )
        shutil.rmtree(staging / ".cache", ignore_errors=True)
        staging.replace(directory)
        with self.lock:
            item.bytes_completed = item.bytes_total
            self._persist(item)
        self._log(item, f"下載完成：outputs/{directory.name}")

    @contextmanager
    def _progress_monitor(self, item: OllamaImport, measure):
        """Set item.bytes_completed from measure() every few seconds while the block runs."""
        stop = threading.Event()

        def monitor() -> None:
            while not stop.wait(3):
                done = measure()
                with self.lock:
                    item.bytes_completed = min(done, item.bytes_total) if item.bytes_total else done
                    self._persist(item)

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    @contextmanager
    def _download_progress(self, item: OllamaImport, root: Path, baseline: int = 0):
        """Report bytes on disk under root while a download runs.

        baseline is what root already held that the download's progress must
        not count, such as GGUFs kept from earlier imports of the same repo.
        """
        with self._progress_monitor(item, lambda: max(0, directory_size(root) - baseline)):
            yield

    def _download_repo_file(
        self, item: OllamaImport, name: str, path: Path, directory: Path, hf_token: str | None
    ) -> None:
        hf_hub_download(
            repo_id=item.repo_id,
            filename=name,
            revision=item.gguf_commit or item.revision,
            token=hf_token,
            local_dir=directory,
        )
        shutil.rmtree(directory / ".cache", ignore_errors=True)
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"下載完成但找不到 {name}")

    def _check_repo_gguf(
        self, item: OllamaImport, path: Path, downloaded: list[Path], expected_parts: int = 1
    ) -> None:
        """Refuse a GGUF whose header says it is no model, deleting what was fetched for it.

        The dropdown's projector/adapter labels are guesses from file names;
        this is the server's own check, on the file itself (the first part of
        a split set carries the whole header).
        """
        try:
            metadata = read_gguf_metadata(path)
            error = gguf_header_import_error(metadata, expected_parts)
        except (OSError, ValueError) as exc:
            metadata, error = {}, f"無法讀取 {path.name} 的 GGUF header：{exc}"
        if error is None:
            self._log(
                item,
                f"GGUF header：general.type = {metadata.get('general.type') or '（未標示）'}，"
                f"architecture = {metadata.get('general.architecture') or '（未標示）'}",
            )
            return
        for file in downloaded:
            file.unlink(missing_ok=True)
        prune_empty_dirs(path.parent, self.output_dir / GGUF_OUTPUT_DIR_NAME / item.output_name)
        self._log(item, "已刪除無法匯入的 GGUF 下載檔")
        raise RuntimeError(error)

    def _ensure_repo_gguf(self, item: OllamaImport, hf_token: str | None) -> Path:
        """Fetch a pre-built GGUF from a repo; nothing to convert or quantize.

        A split set is merged into one file first (_ensure_merged_repo_gguf):
        Ollama takes a single blob per model.
        """
        assert item.gguf_file is not None
        directory = self.output_dir / GGUF_OUTPUT_DIR_NAME / item.output_name
        if not item.gguf_parts:
            # start_from_hf always resolves the parts; anything else gets the
            # same fresh-listing check before a file name is used.
            commit, files = fetch_repo_listing(item.repo_id, item.revision, hf_token)
            entry = resolve_repo_gguf(repo_gguf_entries(files), item.gguf_file)
            with self.lock:
                item.gguf_parts = entry["parts"]
                item.gguf_commit = commit
                self._persist(item)
        parts = item.gguf_parts
        paths = [repo_gguf_local_path(directory, part["name"]) for part in parts]
        directory.mkdir(parents=True, exist_ok=True)
        if len(parts) > 1:
            target = self._ensure_merged_repo_gguf(item, parts, paths, directory, hf_token)
        else:
            target = paths[0]
            expected = parts[0]["size"]
            if repo_file_present(target, expected):
                self._log(item, f"沿用既有 GGUF：{target.name}")
            else:
                free = shutil.disk_usage(directory).free
                if expected and free < int(expected * 1.05):
                    raise RuntimeError(
                        f"下載空間不足：{item.gguf_file} 約需 {format_bytes(int(expected * 1.05))}，"
                        f"目前只有 {format_bytes(free)} 可用。"
                    )
                with self.lock:
                    item.bytes_total = expected
                    item.bytes_completed = 0
                    self._persist(item)
                self._set_phase(item, "downloading")
                self._log(
                    item,
                    f"從 Hugging Face 下載 GGUF：{item.repo_id}@{item.revision} / {item.gguf_file}"
                    + (f"（{format_bytes(expected)}）" if expected else ""),
                )
                with self._download_progress(item, directory, settled_size(directory)):
                    self._download_repo_file(item, parts[0]["name"], target, directory, hf_token)
                self._log(item, f"下載完成：{format_bytes(target.stat().st_size)}")
            self._check_repo_gguf(item, target, [target])
        with self.lock:
            item.artifact_path = str(target)
            item.bytes_total = target.stat().st_size
            item.bytes_completed = 0
            self._persist(item)
        return target

    def _ensure_merged_repo_gguf(
        self,
        item: OllamaImport,
        parts: list[dict],
        paths: list[Path],
        directory: Path,
        hf_token: str | None,
    ) -> Path:
        """Download every part of a split GGUF set and merge them into one file, or reuse one.

        The merge lives in its own folder under .merged/ (merged_gguf_path)
        with a record of the parts it came from (repo path, size, SHA-256). A
        kept merge is reused only when that record matches the set the listing
        shows now; anything else in that folder is an older upload of the set,
        or unproven, and is deleted and merged again. The merge writes to
        .partial and renames on success. Parts already on disk from a failed
        attempt are reused only when their SHA-256 still matches the listing,
        so a failed import resumes without mixing uploads; they are deleted
        once the merge has succeeded.
        """
        root = self.output_dir / GGUF_OUTPUT_DIR_NAME / item.output_name
        target = merged_gguf_path(directory, parts[0]["name"])
        record = merge_record_path(target)
        total = sum(part["size"] for part in parts)
        if merge_record_matches(target, item.repo_id, parts):
            self._log(item, f"沿用既有合併 GGUF：{target.name}（與 repo 目前的 {len(parts)} 個分片相符）")
            remove_files(paths)  # left behind if the last run stopped right after the merge
            prune_empty_dirs(paths[0].parent, root)
            self._check_repo_gguf(item, target, [target, record])
            return target
        tool = llama_gguf_split_tool()
        if not self.gguf_split_available():
            raise RuntimeError(
                f"找不到可執行的 llama-gguf-split：{tool}，無法合併分片 GGUF。"
                "請重建 WebUI image（docker compose up --build -d）或設定 LLAMA_CPP_DIR。"
            )
        if target.exists() or record.exists():
            # Only this code writes in the set's .merged/ folder: what is there
            # is an earlier upload's merge, or one nothing vouches for.
            remove_files([target, record])
            self._log(
                item,
                f"既有的合併 GGUF 無法證明是 repo 目前這組分片合併而成（上游可能已重新上傳，或缺少合併紀錄），"
                f"已刪除並重新下載合併：{target.name}",
            )
        temporary = target.with_suffix(target.suffix + ".partial")
        temporary.unlink(missing_ok=True)
        for part, path in zip(parts, paths):
            if part.get("sha256") and repo_file_present(path, part["size"]):
                self._log(item, f"驗證既有分片的 SHA-256：{path.name}")
                if file_sha256(path) != part["sha256"]:
                    path.unlink()
                    self._log(item, f"既有分片與 repo 目前的內容不符，將重新下載：{path.name}")
        missing = [
            (part, path) for part, path in zip(parts, paths)
            if not repo_file_present(path, part["size"])
        ]
        download_bytes = sum(part["size"] for part, _ in missing)
        # The parts and the merged copy are on disk together until the merge ends.
        required = int((download_bytes + total) * 1.05)
        free = shutil.disk_usage(directory).free
        if total and free < required:
            raise RuntimeError(
                f"分片 GGUF 空間不足：要下載 {len(missing)} 個分片（{format_bytes(download_bytes)}），"
                f"再合併成約 {format_bytes(total)} 的單一檔，預估至少需要 {format_bytes(required)}，"
                f"目前只有 {format_bytes(free)} 可用。"
            )

        with self.lock:
            item.bytes_total = total
            item.bytes_completed = 0
            self._persist(item)
        self._set_phase(item, "downloading")
        self._log(
            item,
            f"從 Hugging Face 下載分片 GGUF：{item.repo_id}@{item.revision} / {target.name}"
            f"（{len(parts)} 個分片，共 {format_bytes(total)}）",
        )
        # Parts already on disk count as done; anything else in the folder does not.
        baseline = settled_size(directory) - (total - download_bytes)
        with self._download_progress(item, directory, baseline):
            for index, (part, path) in enumerate(zip(parts, paths), start=1):
                if repo_file_present(path, part["size"]):
                    self._log(item, f"沿用既有分片 {index}/{len(parts)}：{path.name}")
                else:
                    self._log(
                        item,
                        f"下載分片 {index}/{len(parts)}：{part['name']}（{format_bytes(part['size'])}）",
                    )
                    self._download_repo_file(item, part["name"], path, directory, hf_token)
                if index == 1:
                    # The first part holds the header: refuse a non-model
                    # before fetching the rest of the set.
                    self._check_repo_gguf(item, path, paths, len(parts))
        self._log(item, f"下載完成：{len(parts)} 個分片")

        self._set_phase(item, "merging")
        with self.lock:
            item.bytes_total = total
            item.bytes_completed = 0
            self._persist(item)
        self._log(item, f"合併 {len(parts)} 個分片 → {target.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._progress_monitor(item, lambda: file_size(temporary)):
                self._run_process(item, [str(tool), "--merge", str(paths[0]), str(temporary)])
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError("llama-gguf-split 未產生合併後的 GGUF")
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            prune_empty_dirs(target.parent, root)
            raise RuntimeError(
                f"合併分片失敗：{exc}。已下載的分片保留在 outputs/{GGUF_OUTPUT_DIR_NAME}/{item.output_name}/，"
                "重試時不必重新下載；若是分片本身損壞，請刪除該資料夾後再匯入。"
            ) from exc
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        # The record of what was merged goes in before the file, since a record
        # without its file proves nothing (merge_record_matches). It is only
        # written when it is true: every part downloaded from the listed commit
        # or checked against the listing's SHA-256 above. Without it the merge
        # is used now but never reused.
        if item.gguf_commit and all(part.get("sha256") for part in parts):
            record_temporary = record.with_name(record.name + ".tmp")
            record_temporary.write_text(
                json.dumps(
                    {
                        "repo_id": item.repo_id,
                        "revision": item.revision,
                        "commit": item.gguf_commit,
                        "parts": [_part_identity(part) for part in parts],
                        "merged_size": temporary.stat().st_size,
                        "merged_at": utc_now(),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            record_temporary.replace(record)
        temporary.replace(target)
        remove_files(paths)
        prune_empty_dirs(paths[0].parent, root)
        self._log(
            item,
            f"合併完成：{target.name}（{format_bytes(target.stat().st_size)}），已刪除 {len(parts)} 個分片檔",
        )
        self._check_repo_gguf(item, target, [target, record])
        return target

    def _set_phase(self, item: OllamaImport, phase: str) -> None:
        with self.lock:
            self.stop.check(item)
            item.phase = phase
            self._persist(item)

    def _run_process(self, item: OllamaImport, command: list[str]) -> None:
        self.stop.check(item)
        self._log(item, f"執行：{shlex.join(command)}")
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise RuntimeError(f"無法啟動 GGUF 工具：{exc}") from exc
        assert process.stdout is not None
        def log(line):
            self._log(item, re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line).rstrip())
        return_code = self.stop.wait(item, process, log)
        if return_code != 0:
            raise RuntimeError(f"GGUF 工具執行失敗（exit code {return_code}）")

    @contextmanager
    def _conversion_source(
        self, item: OllamaImport, source: Path, artifact_dir: Path, mtp: MtpPlan | None = None
    ):
        """The directory llama.cpp converts: source itself, or a staging view of it.

        The view links every file of source and replaces only what has to
        differ: a normalized tokenizer_config.json, and for an MTP head taken
        from the base model one extra weight file holding just the mtp.*
        tensors, with the index extended to name it.
        """
        config_path = source / "tokenizer_config.json"
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            normalized, changed = normalize_extra_special_tokens(config)
        except (OSError, ValueError, TypeError):
            changed = False
            normalized = {}
        carry = mtp is not None and mtp.origin == "base"
        if not changed and not carry:
            yield source
            return

        mtp_file = MTP_WEIGHT_FILE
        counter = 1
        while (source / mtp_file).exists():
            counter += 1
            mtp_file = f"model-mtp-{counter}.safetensors"
        staging_root = artifact_dir / f".source-{item.id}"
        # llama.cpp names the model (general.name, general.finetune) after the
        # directory it converts, so a view with a head carried over is named
        # like the output itself: the GGUF says what a direct conversion says.
        staging = staging_root / source.name if carry else staging_root
        shutil.rmtree(staging_root, ignore_errors=True)
        staging.mkdir(parents=True)
        try:
            for path in source.rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(source)
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if changed and relative.as_posix() == "tokenizer_config.json":
                    target.write_text(
                        json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                elif carry and relative.as_posix() == SAFETENSORS_INDEX:
                    # With an index llama.cpp reads only the files it names, and
                    # stops on any tensor it does not list.
                    index = json.loads(path.read_text(encoding="utf-8"))
                    index["weight_map"] = {
                        **index["weight_map"], **{tensor.name: mtp_file for tensor in mtp.tensors}
                    }
                    metadata = index.get("metadata")
                    if isinstance(metadata, dict) and isinstance(metadata.get("total_size"), (int, float)):
                        metadata["total_size"] = metadata["total_size"] + mtp.size
                    target.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
                else:
                    target.symlink_to(path.resolve())
            if changed:
                self._log(
                    item,
                    "已建立相容的 tokenizer metadata 暫存視圖（原始 output 不會被修改）",
                )
            if carry:
                self._log(
                    item,
                    f"複製 MTP 張量：{len(mtp.tensors)} 個 mtp.* 張量（{format_bytes(mtp.size)}）"
                    f"自 {mtp.base} → 暫存視圖的 {mtp_file}",
                )
                written = write_mtp_safetensors(mtp.tensors, staging / mtp_file)
                self._log(
                    item,
                    f"已寫入 {mtp_file}（{format_bytes(written)}，名稱、型別、形狀與位元組皆與基底相同；"
                    "原始 output 不會被修改）",
                )
            yield staging
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)

    def _ensure_gguf(
        self,
        item: OllamaImport,
        source: Path,
        ollama_version: str | None = None,
        hf_token: str | None = None,
    ) -> Path:
        bf16_path, final_path = gguf_artifact_paths(
            self.output_dir, item.output_name, item.quantize, item.include_mtp
        )
        final_path.parent.mkdir(parents=True, exist_ok=True)
        # A converted model can contain its own chat template. An in-place
        # prompt edit invalidates conversions, including BF16 and MTP variants.
        edited = source / PREVIOUS_PROMPT
        changed = edited.stat().st_mtime_ns if edited.is_file() else 0

        def fresh(path: Path) -> bool:
            return path.is_file() and path.stat().st_size > 0 and path.stat().st_mtime_ns >= changed

        if fresh(final_path):
            self._log(item, f"沿用既有 GGUF：{final_path.name}")
            with self.lock:
                item.artifact_path = str(final_path)
                item.bytes_total = final_path.stat().st_size
                item.bytes_completed = 0
                self._persist(item)
            return final_path
        converter, quantizer = llama_cpp_tools()
        if not converter.is_file():
            raise RuntimeError(
                f"找不到 llama.cpp 轉換器：{converter}。請重建 WebUI image 或設定 LLAMA_CPP_DIR。"
            )
        if item.quantize and not quantizer.is_file():
            raise RuntimeError(
                f"找不到 llama-quantize：{quantizer}。請重建 WebUI image 或設定 LLAMA_CPP_DIR。"
            )
        source_size = sum(path.stat().st_size for path in importable_files(source))
        missing_bf16 = not fresh(bf16_path)
        missing_final = not fresh(final_path)
        if missing_bf16:
            # Only a fresh conversion is checked: a GGUF kept from an earlier
            # llama.cpp still has the tensor layout older Ollama releases load.
            blocker = conversion_source_error(source) or ollama_gguf_version_error(
                ollama_version or "", model_architectures(source)
            )
            if blocker:
                raise RuntimeError(blocker)
        mtp = self._prepare_mtp(item, source, hf_token) if item.include_mtp and missing_bf16 else None
        # A head carried over from the base is copied into the staging view
        # and then converted, so it is on disk twice while the BF16 is written.
        carried = mtp.size if mtp is not None and mtp.origin == "base" else 0
        required = 0
        if missing_bf16:
            required += source_size + 2 * carried
        if item.quantize and missing_final:
            required += int((source_size + carried) * QUANTIZED_SIZE_RATIOS[item.quantize])
        free = shutil.disk_usage(final_path.parent).free
        if required and free < int(required * 1.05):
            raise RuntimeError(
                f"GGUF 轉換空間不足：預估至少需要 {format_bytes(int(required * 1.05))}，"
                f"目前只有 {format_bytes(free)} 可用。"
            )

        if missing_bf16:
            self._set_phase(item, "converting_bf16")
            self._log(item, f"轉換 Safetensors → BF16 GGUF：{bf16_path.name}")
            temporary = bf16_path.with_suffix(bf16_path.suffix + ".partial")
            temporary.unlink(missing_ok=True)
            extra_args = conversion_extra_args(source, item.include_mtp)
            if extra_args:
                self._log(item, f"此架構需要額外轉換參數：{' '.join(extra_args)}")
            with self._conversion_source(item, source, final_path.parent, mtp) as conversion_source:
                self._run_process(
                    item,
                    [
                        sys.executable,
                        str(converter),
                        str(conversion_source),
                        "--outfile",
                        str(temporary),
                        "--outtype",
                        "bf16",
                        *extra_args,
                    ],
                )
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError("llama.cpp 未產生 BF16 GGUF 輸出")
            temporary.replace(bf16_path)
        else:
            self._log(item, f"沿用既有 BF16 GGUF：{bf16_path.name}")

        if item.quantize and missing_final:
            self._set_phase(item, "quantizing")
            self._log(item, f"量化 BF16 GGUF → {item.quantize}：{final_path.name}")
            temporary = final_path.with_suffix(final_path.suffix + ".partial")
            temporary.unlink(missing_ok=True)
            self._run_process(
                item,
                [str(quantizer), str(bf16_path), str(temporary), item.quantize],
            )
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError("llama-quantize 未產生量化 GGUF 輸出")
            temporary.replace(final_path)
        elif item.quantize:
            self._log(item, f"沿用既有量化 GGUF：{final_path.name}")

        if item.quantize and not item.keep_intermediate and bf16_path != final_path:
            bf16_path.unlink(missing_ok=True)
            self._log(item, "已移除 BF16 中間檔（可在下次匯入時選擇保留）")

        with self.lock:
            item.artifact_path = str(final_path)
            item.bytes_total = final_path.stat().st_size
            item.bytes_completed = 0
            self._persist(item)
        return final_path

    def _ensure_projector(self, item: OllamaImport, source: Path) -> Path:
        """Convert the model's vision encoder into an mmproj GGUF, or reuse one.

        Ollama stores a vision-language model as a text GGUF plus a separate
        projector layer, so the text-only conversion in _ensure_gguf leaves the
        imported model without image input. The projector comes from the same
        safetensors, and llama.cpp recognizes it as a projector by its GGUF
        metadata, so the file name only has to be distinct from the text GGUF.
        """
        outtype = projector_outtype(source)
        path = projector_artifact_path(self.output_dir, item.output_name, outtype)
        revision = llama_cpp_revision()
        if path.is_file() and path.stat().st_size > 0:
            blocker = projector_reuse_blocker(path, revision)
            if blocker is None:
                self._log(item, f"沿用既有視覺 projector：{path.name}")
                return path
            self._log(item, f"既有視覺 projector {blocker}，重新轉換")
        converter, _ = llama_cpp_tools()
        if not converter.is_file():
            raise RuntimeError(
                f"找不到 llama.cpp 轉換器：{converter}。請重建 WebUI image 或設定 LLAMA_CPP_DIR。"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(path.parent).free
        reserve = PROJECTOR_DISK_RESERVE * (PROJECTOR_F32_RESERVE_FACTOR if outtype == "f32" else 1)
        if free < reserve:
            raise RuntimeError(
                f"視覺 projector 轉換空間不足：至少需要 {format_bytes(reserve)}，"
                f"目前只有 {format_bytes(free)} 可用。"
            )
        if outtype != "f16":
            self._log(item, f"這個模型的視覺 projector 以 {outtype.upper()} 轉換（F16 的在 Ollama 0.40.25 上看圖會失敗）")
        self._set_phase(item, "converting_projector")
        self._log(item, f"轉換視覺編碼器 → mmproj GGUF：{path.name}")
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.unlink(missing_ok=True)
        with self._conversion_source(item, source, path.parent) as conversion_source:
            self._run_process(
                item,
                [
                    sys.executable,
                    str(converter),
                    str(conversion_source),
                    "--mmproj",
                    "--outfile",
                    str(temporary),
                    "--outtype",
                    outtype,
                ],
            )
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("llama.cpp 未產生 mmproj GGUF 輸出")
        record = projector_record_path(path)
        # Dropped first: a record must never describe a file it was not written for.
        record.unlink(missing_ok=True)
        temporary.replace(path)
        if revision is not None:
            record.write_text(json.dumps(projector_record(path, revision)) + "\n", encoding="utf-8")
        # An output has one projector. One in the other float type is what an
        # earlier import converted before this model's type changed, and it
        # must not be the file a later upload to Hugging Face offers.
        for other in PROJECTOR_OUTTYPES:
            stale = projector_artifact_path(self.output_dir, item.output_name, other)
            if stale != path and stale.is_file():
                size = stale.stat().st_size
                stale.unlink()
                self._log(item, f"已移除先前的 {other.upper()} projector：{stale.name}（{format_bytes(size)}）")
        self._log(item, "視覺 projector 會保留在 .gguf/ 目錄，其他量化等級匯入時可直接重用")
        return path

    def _upload_files(
        self, item: OllamaImport, client: OllamaClient, files: list[Path], base: Path | None = None
    ) -> dict[str, str]:
        self._set_phase(item, "uploading")
        digests: dict[str, str] = {}
        completed_before_file = 0
        if item.independent_copy:
            # Defer this import as model_copy also uses OllamaClient.
            from .model_copy import gguf_chunks, gguf_prefix

            if item.resolved_format != "gguf":
                raise RuntimeError("獨立副本需透過 GGUF 匯入")
            self._log(item, "為每個 GGUF 建立獨立權重檔，保留張量內容與量化精度")
        for path in files:
            relative_name = path.relative_to(base).as_posix() if base else path.name
            prefix = gguf_prefix(path) if item.independent_copy else None
            extra = len(prefix) - 24 if prefix else 0
            size = path.stat().st_size + extra
            with self.lock:
                item.bytes_total += extra
                item.current_file = relative_name
                self._persist(item)
            self._log(item, f"計算 SHA-256：{relative_name} ({format_bytes(size)})")
            digest_hash = hashlib.sha256()
            with path.open("rb") as handle:
                if prefix:
                    digest_hash.update(prefix)
                    handle.seek(24)
                while chunk := handle.read(8 * 1024 * 1024):
                    self.stop.check(item)
                    digest_hash.update(chunk)
            digest = f"sha256:{digest_hash.hexdigest()}"
            digests[relative_name] = digest
            if client.blob_exists(digest):
                if prefix:
                    raise RuntimeError("無法建立全新的獨立權重，請重試")
                self._log(item, f"Ollama 已有 blob，略過上傳：{relative_name}")
                with self.lock:
                    item.bytes_completed = completed_before_file + size
                    self._persist(item)
            else:
                last_percent = -1

                def progress(sent: int, total: int) -> None:
                    nonlocal last_percent
                    self.stop.check(item)
                    percent = int(sent * 100 / total) if total else 100
                    with self.lock:
                        item.bytes_completed = completed_before_file + sent
                        self._persist(item)
                    if percent // 10 != last_percent // 10:
                        last_percent = percent
                        self._log(item, f"上傳 {relative_name}：{percent}%")

                if prefix:
                    client.upload_chunks(relative_name, size, digest, gguf_chunks(path, prefix), progress)
                else:
                    client.upload_blob(path, digest, progress)
            completed_before_file += size
        return digests

    def get(self) -> dict | None:
        with self.lock:
            if self.current is None:
                return None
            result = asdict(self.current)
            log_path = self._directory(self.current.id) / "run.log"
            result["log"] = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            return result

    def _run(self, import_id: str, hf_token: str | None = None) -> None:
        with self.lock:
            item = self.current
            if item is None or item.id != import_id:
                return
            item.status = "running"
            item.started_at = utc_now()
            self._persist(item)

        directory = self.output_dir / item.output_name
        try:
            self.stop.check(item)
            # A chosen repo GGUF needs no safetensors snapshot and already
            # knows its format, so the resolve step below must not run: it
            # would read architectures from a directory that never exists.
            if item.repo_id and not item.gguf_file:
                self._ensure_download(item, directory, hf_token)
                with self.lock:
                    item.resolved_format = resolve_import_format(
                        item.import_format, model_architectures(directory)
                    )
                    if item.resolved_format == "safetensors":
                        item.bytes_total = sum(
                            path.stat().st_size for path in importable_files(directory)
                        )
                        item.bytes_completed = 0
                    self._persist(item)
            error = quantize_format_error(item.quantize, item.resolved_format)
            if error:
                raise RuntimeError(error)
            if item.attach_projector:
                error = projector_request_error(item.resolved_format, directory)
                if error:
                    raise RuntimeError(error)
            if item.include_mtp and item.resolved_format != "gguf":
                raise RuntimeError(MTP_FORMAT_ERROR)
            client = OllamaClient(item.base_url)
            if item.independent_copy:
                from .model_copy import check_tags

                check_tags(client, item.model_name)
            version = client.version().get("version", "未知")
            self._log(item, f"已連線至 Ollama {version}：{item.base_url}")
            self._log(item, f"匯入路徑：{item.resolved_format}")
            if item.include_mtp:
                # Drafting with the head needs an Ollama that loads it and
                # knows draft_num_predict, whether or not the GGUF is new.
                blocker = ollama_gguf_version_error(version, model_architectures(directory))
                if blocker:
                    raise RuntimeError(blocker)
            if item.resolved_format == "safetensors":
                compatibility_error = ollama_compatibility_error(
                    version, model_architectures(directory)
                )
                if compatibility_error:
                    raise RuntimeError(compatibility_error)
                # Before the upload: /api/create only answers after it.
                quantize_error = ollama_quantize_error(version, item.quantize)
                if quantize_error:
                    raise RuntimeError(quantize_error)
                files = importable_files(directory)
                digests = self._upload_files(item, client, files, directory)
                create_quantize = item.quantize
            else:
                if item.gguf_file:
                    gguf_path = self._ensure_repo_gguf(item, hf_token)
                    upload = [gguf_path]
                else:
                    if item.attach_projector:
                        # Before the conversion, which can take most of an hour.
                        blocker = ollama_projector_version_error(version, directory)
                        if blocker:
                            raise RuntimeError(blocker)
                    gguf_path = self._ensure_gguf(item, directory, version, hf_token)
                    upload = [gguf_path]
                    if item.attach_projector:
                        projector = self._ensure_projector(item, directory)
                        upload.append(projector)
                        with self.lock:
                            item.bytes_total += projector.stat().st_size
                            self._persist(item)
                digests = self._upload_files(item, client, upload)
                create_quantize = None

            with self.lock:
                item.current_file = None
                item.bytes_completed = item.bytes_total
                self._persist(item)
            quantize_label = item.quantize or "不量化"
            self._set_phase(item, "creating")
            self._log(item, f"建立 Ollama model：{item.model_name}（{quantize_label}）")
            options = mtp_modelfile_options(item.modelfile, item.include_mtp)
            if item.include_mtp:
                drafts = options["parameters"][MTP_DRAFT_PARAMETER]
                if MTP_DRAFT_PARAMETER in parse_modelfile(item.modelfile).get("parameters", {}):
                    self._log(item, f"Modelfile 已設定 PARAMETER {MTP_DRAFT_PARAMETER} {drafts}，照原值使用")
                else:
                    self._log(
                        item,
                        f"加入 PARAMETER {MTP_DRAFT_PARAMETER} {drafts}：Ollama 載入後以 MTP head "
                        "預先草擬 token，只影響生成速度，不改變輸出",
                    )
            if item.independent_copy:
                check_tags(client, item.model_name)
            response = client.create(
                item.model_name,
                digests,
                create_quantize,
                options,
            )
            if response.get("status") != "success":
                raise RuntimeError(f"Ollama 未回報成功：{response}")
            # Ollama now holds its own blob copy, and nothing in the UI can
            # delete a repo GGUF later (delete_output wants a safetensors
            # output), so drop it unless the user asked to keep it for
            # re-imports. Kept until success so a failed create can retry
            # without re-downloading.
            if item.gguf_file and not item.keep_intermediate and item.artifact_path:
                artifact = Path(item.artifact_path)
                artifact.unlink(missing_ok=True)
                if len(item.gguf_parts) > 1:
                    merge_record_path(artifact).unlink(missing_ok=True)
                # A file from a repo subfolder (or a merge's .merged/ folder)
                # leaves its folders behind too.
                prune_empty_dirs(
                    artifact.parent, self.output_dir / GGUF_OUTPUT_DIR_NAME / item.output_name
                )
                self._log(item, "已移除下載的 GGUF（勾選「保留」可重複匯入不需重新下載）")
            with self.lock:
                item.status = "completed"
                item.phase = "completed"
                item.finished_at = utc_now()
                self._log(item, f"匯入完成：{item.model_name}")
        except Exception as exc:
            with self.lock:
                if self.stop.requested == item.id:
                    item.status = item.phase = "cancelled"
                    item.finished_at = utc_now()
                    self._log(item, "任務已取消")
                    return
                item.status = "failed"
                item.phase = "failed"
                item.error = str(exc)
                item.finished_at = utc_now()
                self._log(item, f"錯誤：{exc}")
