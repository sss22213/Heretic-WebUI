# SPDX-License-Identifier: AGPL-3.0-or-later

"""Load a model of the user's Ollama server into the GPU, and unload it.

Some GGUFs carry a lookup table that llama.cpp leaves in the model file
instead of moving it to the GPU: Qwen4's `per_layer_token_embd.weight` is
13.4 GiB. Ollama maps the file into memory and reads the table from it while
it works, so until that part of the file is in the operating system's page
cache, every new token waits for the disk; on a hard disk prompts are then read
at about 100 tokens a second and a reply starts minutes late. Reading that byte
range once, sequentially, puts it in the cache. The page cache belongs to the
host kernel, so a read in this container also serves the Ollama container,
as long as both mount the same files.

A load is a background task of two steps:

1. read the lookup table (when the setting is on, the model files are mounted
   at OLLAMA_MODELS_DIR and the model has one): the model name is mapped to its
   GGUF blob through Ollama's manifests (or the FROM lines of /api/show), the
   GGUF header is parsed here to find the tensors whose names end in
   `token_embd.weight`, and their byte range is read in chunks into one reused
   buffer. Any failure of this step is recorded and the load goes on;
2. ask Ollama to load the model: POST /api/generate without a prompt, which is
   Ollama's documented way to load one (it answers `done_reason: "load"`).

Ollama's API cannot cancel a load. Cancelling the second step only closes the
WebUI's request; Ollama may still finish loading, and the task says so.

Whether the table is in memory is estimated by timing a few dozen single-page
reads at random places of it (with read-ahead switched off): mincore() cannot be
used, because the kernel reports every page as resident to a process that does
not own the file, which is the case for a container that runs as a normal user.
The estimate cannot tell the page cache from a fast SSD, which is fine: either
way the reads are fast.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import statistics
import struct
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from .ollama_models import (
    NAME_PART_PATTERN,
    OllamaAnswerError,
    OllamaTarget,
    OllamaUnreachable,
    _Deadline,
    _error_text,
    _string,
    canonical_model_name,
    exchange,
    modelfile_blob_digests,
    request_json,
    validate_model_name,
)
from .ollama_models import timeouts_from_env as manager_timeouts_from_env
from .ollama_push import _bounded, utc_now

DEFAULT_TIMEOUTS = {"load": 900.0, "unload": 30.0}
TIMEOUT_VARIABLES = {"load": "OLLAMA_LOAD_TIMEOUT", "unload": "OLLAMA_UNLOAD_TIMEOUT"}
TIMEOUT_RANGES = {"load": (10.0, 86_400.0), "unload": (0.5, 600.0)}
MODELS_DIR_VARIABLE = "OLLAMA_MODELS_DIR"
# The key data/settings.json keeps the setting under, beside the UI settings.
PREREAD_SETTING = "ollama_load_preread"

# Tensors read before a load: `token_embd.weight` and `per_layer_token_embd.weight`.
TABLE_SUFFIX = "token_embd.weight"
# An ordinary model's token table is a few hundred MiB; the list marks a model
# only from this size on.
BADGE_BYTES = 1 << 30
# Left free in memory beside the table, or the read is skipped.
MEMORY_RESERVE = 2 << 30
CHUNK_BYTES = 8 << 20
RATE_WINDOW = 10.0
LOG_LINES = 200
# Finished tasks kept for the page; running ones are always kept.
FINISHED_KEPT = 20

# The estimate of whether the table is in memory.
PROBE_SAMPLES = 32
# Cached reads take 0.005-0.01 ms, a hard disk 5-15 ms.
SLOW_READ_MS = 1.0
# A busy hard disk can stall one read for more than a second: the estimate
# stops sampling after this long and reports the reads it made.
PROBE_BUDGET_SECONDS = 2.0

NUM_CTX_LIMIT = 10_000_000
# Ten years: Go's durations end at about 292.
KEEP_ALIVE_LIMIT = 10 * 365 * 24 * 3600
KEEP_ALIVE_TEXT_LIMIT = 40
DURATION_PATTERN = re.compile(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?")

MAX_ANSWER_BYTES = 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
# The details wait this long for the header and the estimate; the list for the
# cached tables (a stuck file system must not hold either).
LOOKUP_SECONDS = 20.0
ANNOTATE_SECONDS = 3.0

MANIFEST_ROOTS = ("manifests-v2", "manifests")
# Ollama's own registry: newer versions file it under ollama.com (in
# manifests-v2), older ones under registry.ollama.ai.
DEFAULT_HOSTS = ("ollama.com", "registry.ollama.ai")
MODEL_MEDIA_TYPE = "application/vnd.ollama.image.model"
DIGEST_PATTERN = re.compile(r"sha256:([0-9a-f]{64})")
HEX_PATTERN = re.compile(r"[0-9a-f]{64}")

ACTIVE = ("preparing", "waiting", "reading", "loading", "cancelling")
FINISHED = ("completed", "failed", "cancelled")

# --- GGUF -----------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
# Bumped when what is kept of a header changes, so older cache entries are read again.
PARSER_VERSION = 1
# Bytes of GGUF's fixed-size value types (ggml's gguf.h, enum gguf_type).
VALUE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
INTEGER_FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
TYPE_STRING = 8
TYPE_ARRAY = 9
# Header limits: a tokenizer's arrays are tens of MB, never this much.
MAX_HEADER_BYTES = 512 << 20
MAX_KEY_BYTES = 64 * 1024
MAX_STRING_BYTES = 64 << 20
MAX_TENSORS = 1_000_000
MAX_KVS = 1_000_000
MAX_DIMS = 8
READ_SIZE = 1 << 20
U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")


class GGUFError(Exception):
    """The file is not a GGUF this parser can read."""


class _HeaderReader:
    """Sequential reads of a file's beginning through one buffer of its own."""

    def __init__(self, handle, size: int) -> None:
        self.handle = handle
        self.size = size
        self.buffer = bytearray()
        self.position = 0  # in the buffer
        self.offset = 0  # of the buffer's first byte in the file

    def tell(self) -> int:
        return self.offset + self.position

    def _need(self, count: int) -> None:
        if len(self.buffer) - self.position >= count:
            return
        if self.tell() + count > min(self.size, MAX_HEADER_BYTES):
            if self.tell() + count > self.size:
                raise GGUFError("檔案在 GGUF 標頭中間就結束了")
            raise GGUFError(f"GGUF 標頭超過 {MAX_HEADER_BYTES >> 20} MiB，不像正常的模型檔")
        del self.buffer[:self.position]
        self.offset += self.position
        self.position = 0
        while len(self.buffer) < count:
            chunk = self.handle.read(max(count - len(self.buffer), READ_SIZE))
            if not chunk:
                raise GGUFError("檔案在 GGUF 標頭中間就結束了")
            self.buffer += chunk

    def bytes(self, count: int) -> bytes:
        self._need(count)
        value = bytes(self.buffer[self.position:self.position + count])
        self.position += count
        return value

    def u32(self) -> int:
        self._need(4)
        (value,) = U32.unpack_from(self.buffer, self.position)
        self.position += 4
        return value

    def u64(self) -> int:
        self._need(8)
        (value,) = U64.unpack_from(self.buffer, self.position)
        self.position += 8
        return value

    def skip(self, count: int) -> None:
        if len(self.buffer) - self.position >= count:
            self.position += count
            return
        target = self.tell() + count
        if target > min(self.size, MAX_HEADER_BYTES):
            self._need(count)  # raises with the reason
        self.handle.seek(target)
        self.buffer = bytearray()
        self.offset = target
        self.position = 0

    def string(self, limit: int) -> bytes:
        length = self.u64()
        if length > limit:
            raise GGUFError(f"GGUF 標頭中有一個 {length} 位元組的字串，不像正常的模型檔")
        return self.bytes(length)

    def skip_strings(self, count: int) -> None:
        """An array of strings: the tokenizer's has hundreds of thousands."""
        buffer_length = len(self.buffer)
        for _ in range(count):
            if buffer_length - self.position < 8:
                self._need(8)
                buffer_length = len(self.buffer)
            (length,) = U64.unpack_from(self.buffer, self.position)
            self.position += 8
            if length > MAX_STRING_BYTES:
                raise GGUFError(f"GGUF 標頭中有一個 {length} 位元組的字串，不像正常的模型檔")
            if buffer_length - self.position >= length:
                self.position += length
            else:
                self.skip(length)
                buffer_length = len(self.buffer)


def _align(value: int, alignment: int) -> int:
    return value + (-value % alignment)


def read_gguf_tables(path: str | os.PathLike, suffix: str = TABLE_SUFFIX) -> dict:
    """The tensors of a GGUF whose names end in `suffix`, with their byte ranges.

    Reads the header only, sequentially. A tensor's length is the distance to
    the next tensor's offset (or to the end of the file for the last one), so
    no table of quantization sizes is needed; it includes the alignment padding.
    Raises GGUFError (or OSError) for a file it cannot read.
    """
    started = time.monotonic()
    with open(path, "rb", buffering=0) as handle:
        size = os.fstat(handle.fileno()).st_size
        reader = _HeaderReader(handle, size)
        if reader.bytes(4) != GGUF_MAGIC:
            raise GGUFError("不是 GGUF 檔案（開頭不是 GGUF）")
        version = reader.u32()
        if version not in (2, 3):
            raise GGUFError(f"不支援的 GGUF 版本 {version}")
        tensor_count = reader.u64()
        kv_count = reader.u64()
        if tensor_count > MAX_TENSORS or kv_count > MAX_KVS:
            raise GGUFError("GGUF 標頭的張量或中繼資料數量不合理")
        alignment = 32
        architecture = None
        for _ in range(kv_count):
            key = reader.string(MAX_KEY_BYTES)
            kind = reader.u32()
            if kind == TYPE_STRING:
                if key == b"general.architecture":
                    architecture = reader.string(256).decode("utf-8", "replace")
                else:
                    length = reader.u64()
                    if length > MAX_STRING_BYTES:
                        raise GGUFError(f"GGUF 標頭中有一個 {length} 位元組的字串，不像正常的模型檔")
                    reader.skip(length)
            elif kind == TYPE_ARRAY:
                element = reader.u32()
                count = reader.u64()
                if element == TYPE_STRING:
                    reader.skip_strings(count)
                elif element in VALUE_SIZES:
                    reader.skip(count * VALUE_SIZES[element])
                else:
                    raise GGUFError(f"GGUF 中繼資料 {key[:80].decode('utf-8', 'replace')} 的陣列型別 {element} 無法讀取")
            elif kind in VALUE_SIZES:
                raw = reader.bytes(VALUE_SIZES[kind])
                if key == b"general.alignment" and kind in INTEGER_FORMATS:
                    (alignment,) = struct.unpack(INTEGER_FORMATS[kind], raw)
            else:
                raise GGUFError(f"GGUF 中繼資料 {key[:80].decode('utf-8', 'replace')} 的型別 {kind} 無法讀取")
        if not 1 <= alignment <= (1 << 20):
            raise GGUFError(f"GGUF 的 general.alignment 不合理：{alignment}")
        tensors: list[tuple[int, str]] = []
        for _ in range(tensor_count):
            name = reader.string(MAX_KEY_BYTES).decode("utf-8", "replace")
            dimensions = reader.u32()
            if not 1 <= dimensions <= MAX_DIMS:
                raise GGUFError(f"張量 {name[:80]} 的維度數 {dimensions} 不合理")
            reader.skip(8 * dimensions)
            reader.u32()  # the type: the length comes from the offsets
            tensors.append((reader.u64(), name))
        data_offset = _align(reader.tell(), alignment)
    data_size = size - data_offset
    if data_size < 0:
        raise GGUFError("GGUF 的資料區在檔案結尾之後")
    tensors.sort()
    tables = []
    for index, (offset, name) in enumerate(tensors):
        end = tensors[index + 1][0] if index + 1 < len(tensors) else data_size
        if offset > data_size or end > data_size or end < offset:
            raise GGUFError(f"張量 {name[:80]} 的位置超出檔案範圍")
        if name.endswith(suffix):
            tables.append({"name": name, "offset": data_offset + offset, "size": end - offset})
    return {
        "parser": PARSER_VERSION,
        "version": version,
        "architecture": architecture,
        "alignment": alignment,
        "tensor_count": tensor_count,
        "data_offset": data_offset,
        "file_size": size,
        "tables": tables,
        "table_bytes": sum(table["size"] for table in tables),
        "parse_ms": round((time.monotonic() - started) * 1000, 1),
    }


def merged_ranges(tables: Iterable[dict]) -> list[tuple[int, int]]:
    """(start, length) of the tables, in file order, touching ones joined."""
    ranges: list[list[int]] = []
    for start, length in sorted((table["offset"], table["size"]) for table in tables if table["size"] > 0):
        if ranges and start <= ranges[-1][0] + ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], start + length - ranges[-1][0])
        else:
            ranges.append([start, length])
    return [(start, length) for start, length in ranges]


# --- where the model files are ----------------------------------------------------


def models_dir_from_env(environ=None) -> str | None:
    environ = os.environ if environ is None else environ
    return str(environ.get(MODELS_DIR_VARIABLE, "") or "").strip() or None


def models_dir_state(path: str | None) -> dict:
    """Whether the WebUI can read Ollama's models directory, and why not."""
    def state(reason: str | None, detail: str | None) -> dict:
        return {"configured": bool(path), "reachable": reason is None, "path": path,
                "reason": reason, "detail": detail}

    if not path:
        return state("not_configured", "沒有設定 OLLAMA_MODELS_DIR")
    root = Path(path)
    try:
        if not root.is_dir():
            return state("not_a_directory", f"OLLAMA_MODELS_DIR（{path}）不是目錄，或容器裡沒有這個路徑")
        if not (root / "blobs").is_dir() or not any((root / name).is_dir() for name in MANIFEST_ROOTS):
            return state("no_blobs", f"{path} 裡沒有 blobs 與 manifests 目錄，不像 Ollama 的 models 目錄")
        if not os.access(root / "blobs", os.R_OK | os.X_OK):
            return state("unreadable", f"WebUI 沒有權限讀取 {path}/blobs")
    except OSError as exc:
        return state("unreadable", f"無法讀取 {path}：{exc.strerror or exc}")
    return state(None, None)


def manifest_parts(name: str) -> tuple[tuple[str, ...], str, str, str] | None:
    """(hosts to try, namespace, model, tag) of a model name; None for a name
    that cannot be a manifest path (a registry host with a port, say)."""
    head, _slash, last = name.strip().rpartition("/")
    model, colon, tag = last.partition(":")
    tag = tag if colon else "latest"
    parts = (head.split("/") if head else []) + [model]
    if len(parts) == 1:
        hosts, namespace = DEFAULT_HOSTS, "library"
    elif len(parts) == 2:
        hosts, namespace = DEFAULT_HOSTS, parts[0]
    elif len(parts) == 3:
        host, namespace = parts[0], parts[1]
        hosts = DEFAULT_HOSTS if host.casefold() in DEFAULT_HOSTS else (host,)
    else:
        return None
    if not all(NAME_PART_PATTERN.fullmatch(part) and len(part) <= 255 for part in (*hosts, namespace, model, tag)):
        return None
    return hosts, namespace, model, tag


def _find_file(base: Path, parts: tuple[str, ...]) -> Path | None:
    """base/parts..., exactly or else with each part matched case-insensitively."""
    exact = base.joinpath(*parts)
    try:
        if exact.is_file():
            return exact
    except OSError:
        return None
    current = base
    for part in parts:
        try:
            entries = os.listdir(current)
        except OSError:
            return None
        folded = part.casefold()
        match = next((entry for entry in entries if entry.casefold() == folded), None)
        if match is None:
            return None
        current = current / match
    try:
        return current if current.is_file() else None
    except OSError:
        return None


def manifest_digests(models_dir: str, name: str) -> list[str]:
    """The weight blobs a model's manifest names (hex digests), or [] when no
    manifest of that name is found."""
    parsed = manifest_parts(name)
    if parsed is None:
        return []
    hosts, namespace, model, tag = parsed
    root = Path(models_dir)
    for directory in MANIFEST_ROOTS:
        for host in hosts:
            path = _find_file(root / directory, (host, namespace, model, tag))
            if path is None:
                continue
            try:
                with open(path, "rb") as handle:
                    data = json.loads(handle.read(MAX_MANIFEST_BYTES + 1)[:MAX_MANIFEST_BYTES])
            except (OSError, ValueError):
                continue
            layers = data.get("layers") if isinstance(data, dict) else None
            digests = []
            for layer in layers if isinstance(layers, list) else []:
                if not isinstance(layer, dict) or layer.get("mediaType") != MODEL_MEDIA_TYPE:
                    continue
                match = DIGEST_PATTERN.fullmatch(str(layer.get("digest") or ""))
                if match and match.group(1) not in digests:
                    digests.append(match.group(1))
            if digests:
                return digests
    return []


def blob_path(models_dir: str, digest: str) -> Path:
    """The blob of a hex digest; never a path outside blobs/."""
    if not HEX_PATTERN.fullmatch(digest):
        raise ValueError("無效的 blob digest")
    return Path(models_dir) / "blobs" / f"sha256-{digest}"


# --- memory ------------------------------------------------------------------------


def memory_state() -> dict:
    """MemAvailable from /proc/meminfo and the container's memory limit (cgroup), in bytes."""
    available = None
    try:
        with open("/proc/meminfo", encoding="ascii", errors="replace") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        available = None
    limit = None
    for candidate in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(candidate, encoding="ascii") as handle:
                text = handle.read().strip()
        except OSError:
            continue
        if text.isdigit() and int(text) < (1 << 60):
            limit = int(text)
        break
    return {"available": available, "limit": limit}


def _gib(value: int | None) -> str:
    return "?" if value is None else f"{value / (1 << 30):.1f} GiB"


# --- is it in memory? -------------------------------------------------------------------


def probe_residency(path: str | os.PathLike, ranges: list[tuple[int, int]],
                    samples: int = PROBE_SAMPLES, rng: random.Random | None = None,
                    budget: float = PROBE_BUDGET_SECONDS) -> dict:
    """Time single-page reads at random places of the ranges, read-ahead off.

    A slow read went to the disk; the fraction of slow ones estimates how much
    of the ranges is not in memory. Stops early once `budget` seconds passed.
    """
    rng = rng or random.Random()
    page = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
    total = sum(length for _start, length in ranges)
    if total <= 0 or samples <= 0:
        raise ValueError("沒有可以估計的範圍")
    times: list[float] = []
    stop = time.monotonic() + budget
    descriptor = os.open(path, os.O_RDONLY)
    try:
        if hasattr(os, "posix_fadvise"):
            for start, length in ranges:
                os.posix_fadvise(descriptor, start, length, os.POSIX_FADV_RANDOM)
        for _ in range(samples):
            if times and time.monotonic() > stop:
                break
            point = rng.randrange(total)
            for start, length in ranges:
                if point < length:
                    offset = start + point
                    break
                point -= length
            offset -= offset % page
            began = time.perf_counter_ns()
            os.pread(descriptor, page, offset)
            times.append((time.perf_counter_ns() - began) / 1e6)
    finally:
        os.close(descriptor)
    slow = sum(value > SLOW_READ_MS for value in times)
    fraction = slow / len(times)
    if fraction <= 0.1:
        estimate = "in_memory"
    elif fraction >= 0.9:
        estimate = "not_in_memory"
    else:
        estimate = "partly"
    return {
        "samples": len(times),
        "planned": samples,
        "slow": slow,
        "slow_fraction": round(fraction, 3),
        "median_ms": round(statistics.median(times), 3),
        "max_ms": round(max(times), 3),
        "threshold_ms": SLOW_READ_MS,
        "estimate": estimate,
    }


def residency_text(result: dict) -> str:
    words = {"in_memory": "大概都在記憶體中", "partly": "部分在記憶體中", "not_in_memory": "大概不在記憶體中"}
    return (f"查表{words.get(result['estimate'], result['estimate'])}（隨機讀 {result['samples']} 次，"
            f"{result['slow']} 次超過 {result['threshold_ms']:g} ms，中位數 {result['median_ms']:g} ms）")


# --- input -------------------------------------------------------------------------------


def timeouts_from_env(environ=None) -> dict[str, float]:
    """The load and unload deadlines, in seconds, from the environment."""
    environ = os.environ if environ is None else environ
    timeouts = {}
    for kind, default in DEFAULT_TIMEOUTS.items():
        raw = str(environ.get(TIMEOUT_VARIABLES[kind], "") or "").strip()
        try:
            value = float(raw) if raw else default
        except ValueError:
            value = default
        if not math.isfinite(value) or value <= 0:
            value = default
        low, high = TIMEOUT_RANGES[kind]
        timeouts[kind] = min(max(value, low), high)
    return timeouts


def parse_num_ctx(value) -> int | None:
    """The context length to load with; None for Ollama's own. ValueError in zh-TW."""
    if value is None:
        return None
    message = "上下文長度請填正整數，或留空使用 Ollama 的預設"
    if isinstance(value, bool):
        raise ValueError(message)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if not re.fullmatch(r"\d{1,12}", text):
            raise ValueError(message)
        value = int(text)
    if not isinstance(value, int) or value < 1:
        raise ValueError(message)
    if value > NUM_CTX_LIMIT:
        raise ValueError(f"上下文長度不可超過 {NUM_CTX_LIMIT:,}")
    return value


def parse_keep_alive(value) -> tuple[str | None, int | str | None]:
    """(as shown, as sent to Ollama) of a keep-alive; (None, None) for Ollama's own.

    Seconds as an integer, a duration of hours, minutes and seconds (10m, 1h,
    1h30m, 30s), or -1 to keep the model loaded. ValueError in zh-TW otherwise.
    """
    if value is None:
        return None, None
    message = "保持載入時間請填秒數（例如 300）、時間長度（例如 10m、1h、30s），或 -1 代表一直保持載入"
    if isinstance(value, bool):
        raise ValueError(message)
    if isinstance(value, int):
        text = str(value)
    elif isinstance(value, str):
        text = value.strip().lower()
    else:
        raise ValueError(message)
    if not text:
        return None, None
    if len(text) > KEEP_ALIVE_TEXT_LIMIT:
        raise ValueError(message)
    zero = "0 會在載入後立刻卸載模型；要卸載請用「卸載」"
    if re.fullmatch(r"-?\d+", text):
        seconds = int(text)
        if seconds == -1:
            return "-1", -1
        if seconds < 0:
            raise ValueError("負數只接受 -1（一直保持載入）")
        if seconds == 0:
            raise ValueError(zero)
        if seconds > KEEP_ALIVE_LIMIT:
            raise ValueError("保持載入時間不可超過 10 年；要一直保持載入請填 -1")
        return str(seconds), seconds
    match = DURATION_PATTERN.fullmatch(text)
    if not match or not any(match.groups()):
        raise ValueError(message)
    hours, minutes, seconds = (int(group or 0) for group in match.groups())
    total = hours * 3600 + minutes * 60 + seconds
    if total == 0:
        raise ValueError(zero)
    if total > KEEP_ALIVE_LIMIT:
        raise ValueError("保持載入時間不可超過 10 年；要一直保持載入請填 -1")
    return text, text


class OllamaLoadRequest(BaseModel):
    name: str = Field(min_length=1, max_length=500)
    base_url: str | None = Field(default=None, max_length=500)
    num_ctx: int | str | None = None
    keep_alive: int | str | None = None
    # Sent again after the user confirmed loading while a GPU task runs.
    confirm_gpu: bool = False


class OllamaUnloadRequest(BaseModel):
    name: str = Field(min_length=1, max_length=500)
    base_url: str | None = Field(default=None, max_length=500)


class PrereadSettingRequest(BaseModel):
    preread: bool


# --- the tasks ---------------------------------------------------------------------------


class LoadRefused(Exception):
    """The request cannot be carried out; the endpoint answers status_code."""

    def __init__(self, status_code: int, status: str, message: str, **extra) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.status = status
        self.message = message
        self.extra = extra

    def body(self) -> dict:
        return {"status": self.status, "detail": self.message, **self.extra}


class _Failure(Exception):
    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


class _Cancelled(Exception):
    pass


def _preread_state() -> dict:
    # `reason` says why the step was skipped or failed; `detail` in zh-TW.
    # `dir_reason`, `memory` and `shared_with` give the page what it needs to say why in any language.
    return {"state": "pending", "reason": None, "detail": None, "dir_reason": None, "memory": None,
            "shared_with": None, "blob": None, "tables": [], "bytes_done": 0, "bytes_total": 0, "seconds": None}


def _load_state() -> dict:
    return {"state": "pending", "reason": None, "detail": None, "done_reason": None, "seconds": None}


@dataclass
class LoadTask:
    id: str
    status: str
    name: str
    base_url: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    num_ctx: int | None = None
    keep_alive: str | None = None
    confirm_gpu: bool = False
    preread_enabled: bool = True
    preread: dict = field(default_factory=_preread_state)
    load: dict = field(default_factory=_load_state)
    residency: dict | None = None
    error_kind: str | None = None
    error: str | None = None


class _Run:
    """A task and what only its worker needs."""

    def __init__(self, task: LoadTask, key: tuple[str, str], keep_alive) -> None:
        self.task = task
        self.key = key
        self.keep_alive = keep_alive
        self.cancel = threading.Event()
        self.deadline: _Deadline | None = None
        self.log: deque[str] = deque(maxlen=LOG_LINES)
        self.samples: deque[tuple[float, int]] = deque()
        self.read_started: float | None = None
        self.load_started: float | None = None
        self.path: Path | None = None
        self.ranges: list[tuple[int, int]] = []


class HeaderCache:
    """Parsed GGUF headers by blob digest: blobs are content-addressed, so a
    digest's header never changes. Kept in a JSON file when given one."""

    LIMIT = 500

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._entries: dict[str, dict] | None = None

    def _load(self) -> dict[str, dict]:
        if self._entries is None:
            entries = {}
            if self.path is not None:
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    raw = {}
                if isinstance(raw, dict):
                    entries = {key: value for key, value in raw.items()
                               if HEX_PATTERN.fullmatch(str(key)) and isinstance(value, dict)
                               and value.get("parser") == PARSER_VERSION}
            self._entries = entries
        return self._entries

    def get(self, digest: str, size: int | None = None) -> dict | None:
        with self._lock:
            entry = self._load().get(digest)
        if entry is None or (size is not None and entry.get("file_size") != size):
            return None
        return entry

    def put(self, digest: str, entry: dict) -> None:
        with self._lock:
            entries = self._load()
            entries.pop(digest, None)
            entries[digest] = entry
            while len(entries) > self.LIMIT:
                entries.pop(next(iter(entries)))
            if self.path is None:
                return
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
                temporary.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
                temporary.replace(self.path)
            except OSError:
                pass  # only a cache: the next process parses again


class OllamaLoadService:
    """Load and unload models of an Ollama server; one load per model at a time."""

    def __init__(
        self,
        default_base_url: str,
        models_dir: str | None = None,
        timeouts: dict[str, float] | None = None,
        show_timeout: float | None = None,
        cache_path: Path | None = None,
        load_preread: Callable[[], object] | None = None,
        save_preread: Callable[[bool], None] | None = None,
        gpu_busy: Callable[[], list[str]] | None = None,
        in_use: Callable[[], dict[str, str]] | None = None,
        memory: Callable[[], dict] | None = None,
        chunk_bytes: int = CHUNK_BYTES,
        probe_samples: int = PROBE_SAMPLES,
        environ=None,
    ) -> None:
        self.default_base_url = default_base_url
        self.models_dir = models_dir if models_dir is not None else models_dir_from_env(environ)
        self.timeouts = {**DEFAULT_TIMEOUTS, **(timeouts or timeouts_from_env(environ))}
        self.show_timeout = show_timeout or manager_timeouts_from_env(environ)["show"]
        self.cache = HeaderCache(cache_path)
        self._load_preread = load_preread or (lambda: None)
        self._save_preread = save_preread or (lambda value: None)
        self._gpu_busy = gpu_busy or list
        self._in_use = in_use or dict
        self._memory = memory or memory_state
        self.chunk_bytes = chunk_bytes
        self.probe_samples = probe_samples
        self._lock = threading.Lock()
        self._runs: dict[str, _Run] = {}
        self._parse_locks: dict[str, threading.Lock] = {}
        self._blob_locks: dict[str, threading.Lock] = {}
        # A blob being read: which load reads it, for a load that waits.
        self._blob_readers: dict[str, str] = {}
        # A blob's last complete read: (monotonic time, model name).
        self._blob_read: dict[str, tuple[float, str]] = {}

    def target(self, base_url: str | None) -> OllamaTarget:
        """The caller's address, or the server default; ValueError if invalid."""
        return OllamaTarget(base_url if (base_url or "").strip() else self.default_base_url)

    # --- the setting and the page's state ----------------------------------------

    def preread_setting(self) -> bool:
        try:
            value = self._load_preread()
        except Exception:  # noqa: BLE001 - a missing setting is the default
            value = None
        return value if isinstance(value, bool) else True

    def set_preread(self, value: bool) -> dict:
        self._save_preread(bool(value))
        return {"preread": self.preread_setting(), "models_dir": self.models_dir_state()}

    def models_dir_state(self) -> dict:
        return models_dir_state(self.models_dir)

    def status(self) -> dict:
        return {
            "tasks": self.snapshots(),
            "preread": self.preread_setting(),
            "models_dir": self.models_dir_state(),
            "timeouts": dict(self.timeouts),
            "badge_bytes": BADGE_BYTES,
            "default_base_url": self.default_base_url,
        }

    def snapshots(self) -> list[dict]:
        with self._lock:
            runs = sorted(self._runs.values(), key=lambda run: run.task.created_at, reverse=True)
            return [self._snapshot(run) for run in runs]

    def snapshot(self, task_id: str) -> dict:
        with self._lock:
            run = self._runs.get(task_id)
            if run is None:
                raise KeyError(task_id)
            return self._snapshot(run)

    def _snapshot(self, run: _Run) -> dict:
        task = run.task
        result = asdict(task)
        result["active"] = task.status in ACTIVE
        result["log"] = list(run.log)
        preread = result["preread"]
        now = time.monotonic()
        rate = self._rate(run) if preread["state"] == "running" else None
        preread["rate_bytes_per_s"] = rate
        left = preread["bytes_total"] - preread["bytes_done"]
        preread["eta_seconds"] = round(left / rate, 1) if rate and left > 0 else None
        if preread["state"] == "running" and run.read_started is not None:
            preread["seconds"] = round(now - run.read_started, 1)
        preread["percent"] = (
            round(min(100.0, 100.0 * preread["bytes_done"] / preread["bytes_total"]), 1)
            if preread["bytes_total"] else None
        )
        if result["load"]["state"] == "running" and run.load_started is not None:
            result["load"]["seconds"] = round(now - run.load_started, 1)
        result["load_timeout"] = self.timeouts["load"]
        return result

    @staticmethod
    def _rate(run: _Run) -> float | None:
        if len(run.samples) < 2:
            return None
        (first_time, first_bytes), (last_time, last_bytes) = run.samples[0], run.samples[-1]
        if last_time - first_time < 0.5:
            return None
        return round(max(0.0, (last_bytes - first_bytes) / (last_time - first_time)), 1)

    def in_use(self) -> dict[str, str]:
        """The models a load runs for, for the delete and rename guard.

        Read without the lock: this runs on the event loop, and a task's
        status is replaced, never changed in place.
        """
        return {
            run.task.name: f"WebUI 正在載入此模型（{run.task.name}）"
            for run in list(self._runs.values()) if run.task.status in ACTIVE
        }

    def _others_in_use(self) -> dict[str, str]:
        own = set(self.in_use().items())
        return {
            canonical_model_name(name): reason
            for name, reason in (self._in_use() or {}).items()
            if isinstance(name, str) and name.strip() and (name, reason) not in own
        }

    def _active(self, key: tuple[str, str]) -> _Run | None:
        return next((run for run in self._runs.values() if run.key == key and run.task.status in ACTIVE), None)

    # --- the lookup table ---------------------------------------------------------------

    def _header(self, digest: str) -> dict:
        """The parsed header of a blob, from the cache or read now."""
        path = blob_path(self.models_dir, digest)
        size = path.stat().st_size
        cached = self.cache.get(digest, size)
        if cached is not None:
            return cached
        with self._lock:
            lock = self._parse_locks.setdefault(digest, threading.Lock())
        with lock:
            cached = self.cache.get(digest, size)
            if cached is not None:
                return cached
            entry = read_gguf_tables(path)
            self.cache.put(digest, entry)
            return entry

    def locate(self, name: str, modelfile_digests: list[str] | None = None) -> dict | None:
        """The model's weight blob and its lookup table, or None when no blob
        of the model is found. Raises GGUFError or OSError for a blob that
        cannot be read.

        The manifest comes first; the FROM lines of /api/show are the fallback.
        A vision model's projector is a GGUF too: of several blobs, the one with
        the largest table is taken.
        """
        source = "manifest"
        digests = manifest_digests(self.models_dir, name)
        if not digests and modelfile_digests:
            source = "modelfile"
            digests = [digest for digest in modelfile_digests if HEX_PATTERN.fullmatch(str(digest))][:8]
        best = None
        failure: Exception | None = None
        for digest in digests:
            path = blob_path(self.models_dir, digest)
            try:
                if not path.is_file():
                    continue
                header = self._header(digest)
            except (GGUFError, OSError) as exc:
                failure = failure or exc
                continue
            if best is None or header["table_bytes"] > best[1]["table_bytes"]:
                best = (digest, header)
        if best is None:
            if failure is not None:
                raise failure
            return None
        digest, header = best
        return {"digest": digest, "path": blob_path(self.models_dir, digest), "header": header, "source": source}

    @staticmethod
    def _table_summary(header: dict) -> dict:
        return {
            "size": header["table_bytes"],
            "badge": header["table_bytes"] >= BADGE_BYTES,
            "tensors": [{"name": table["name"], "size": table["size"]} for table in header["tables"]],
        }

    def lookup_table(self, name: str, modelfile_digests: list[str] | None = None, probe: bool = True) -> dict:
        """What the details show of a model's lookup table; never raises."""
        state = self.models_dir_state()
        if not state["reachable"]:
            return {"status": "unavailable", "reason": state["reason"], "detail": state["detail"], "path": state["path"]}
        try:
            found = self.locate(name, modelfile_digests)
        except GGUFError as exc:
            return {"status": "error", "detail": f"模型檔的 GGUF 標頭無法讀取：{exc}"}
        except OSError as exc:
            return {"status": "error", "detail": f"無法讀取模型檔：{exc.strerror or exc}"}
        if found is None:
            return {"status": "not_found", "detail": "在 OLLAMA_MODELS_DIR 裡找不到這個模型的模型檔"}
        header = found["header"]
        result = {
            "status": "ok",
            "blob": found["digest"][:12],
            "source": found["source"],
            "architecture": header.get("architecture"),
            "file_size": header["file_size"],
            **self._table_summary(header),
            "residency": None,
            "residency_error": None,
        }
        ranges = merged_ranges(header["tables"])
        if probe and ranges:
            try:
                result["residency"] = probe_residency(found["path"], ranges, self.probe_samples)
            except (OSError, ValueError) as exc:
                result["residency_error"] = f"無法估計：{getattr(exc, 'strerror', None) or exc}"
        return result

    async def lookup_table_async(self, name: str, modelfile_digests: list[str] | None = None) -> dict:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self.lookup_table, name, modelfile_digests), timeout=LOOKUP_SECONDS
            )
        except TimeoutError:
            return {"status": "error", "detail": f"讀取模型檔超過 {LOOKUP_SECONDS:g} 秒，稍後再開一次詳細資料"}

    def cached_tables(self, names: list[str]) -> dict[str, dict]:
        """The lookup tables already known, by model name: manifests only, no
        header read and no estimate (the list must stay cheap)."""
        if not models_dir_state(self.models_dir)["reachable"]:
            return {}
        known = {}
        for name in names:
            best = None
            for digest in manifest_digests(self.models_dir, name):
                header = self.cache.get(digest)
                if header is not None and (best is None or header["table_bytes"] > best["table_bytes"]):
                    best = header
            if best is not None:
                known[name] = self._table_summary(best)
        return known

    async def annotate_models(self, models: list[dict]) -> None:
        """Adds `lookup_table` (or None when unknown) to each model of the list."""
        names = [model["name"] for model in models if isinstance(model, dict) and model.get("name")]
        try:
            known = await asyncio.wait_for(asyncio.to_thread(self.cached_tables, names), timeout=ANNOTATE_SECONDS)
        except TimeoutError:
            known = {}
        for model in models:
            if isinstance(model, dict):
                model["lookup_table"] = known.get(model.get("name"))

    # --- starting and stopping ---------------------------------------------------------

    def start(self, name: str, base_url: str | None = None, num_ctx=None, keep_alive=None,
              confirm_gpu: bool = False) -> dict:
        """Start a load; ValueError for bad input, LoadRefused when it cannot run now."""
        target = self.target(base_url)
        name = validate_model_name(name)
        num_ctx = parse_num_ctx(num_ctx)
        keep_alive_text, keep_alive_value = parse_keep_alive(keep_alive)
        jobs = [str(job) for job in (self._gpu_busy() or [])]
        if jobs and not confirm_gpu:
            raise LoadRefused(
                409, "gpu_busy",
                "WebUI 正在執行使用 GPU 的工作：" + "、".join(jobs)
                + "。如果 Ollama 在這台機器上，載入模型會佔用這些工作需要的 VRAM，可能讓它們失敗。",
                jobs=jobs,
            )
        preread = self.preread_setting()
        key = (target.address, canonical_model_name(name))
        with self._lock:
            current = self._active(key)
            if current is not None:
                raise LoadRefused(409, "busy", f"{current.task.name} 已經在載入中，請等它結束或先取消",
                                  task=self._snapshot(current))
            task = LoadTask(
                id=uuid.uuid4().hex,
                status="preparing",
                name=name,
                base_url=target.url,
                created_at=utc_now(),
                num_ctx=num_ctx,
                keep_alive=keep_alive_text,
                confirm_gpu=bool(confirm_gpu),
                preread_enabled=preread,
            )
            run = _Run(task, key, keep_alive_value)
            self._runs[task.id] = run
            self._prune()
            options = [f"上下文長度 {num_ctx}" if num_ctx else "上下文長度用 Ollama 的預設",
                       f"保持載入 {keep_alive_text}" if keep_alive_text else "保持載入時間用 Ollama 的預設"]
            self._log(run, f"載入 {name}（Ollama：{target.url}；{'，'.join(options)}）")
            if jobs:
                self._log(run, "使用者確認了在 GPU 工作執行中載入：" + "、".join(jobs))
        threading.Thread(target=self._work, args=(run,), name="ollama-load", daemon=True).start()
        return self.snapshot(task.id)

    def _prune(self) -> None:
        """Called with the lock held."""
        finished = sorted((run for run in self._runs.values() if run.task.status in FINISHED),
                          key=lambda run: run.task.created_at)
        for run in finished[:max(0, len(finished) - FINISHED_KEPT)]:
            del self._runs[run.task.id]

    def cancel(self, task_id: str) -> dict:
        with self._lock:
            run = self._runs.get(task_id)
            if run is None:
                raise KeyError(task_id)
            if run.task.status not in ACTIVE:
                raise LoadRefused(409, "not_active", "這個載入工作已經結束")
            if run.task.status != "cancelling":
                run.task.status = "cancelling"
                self._log(run, "取消載入")
            run.cancel.set()
            deadline = run.deadline
        if deadline is not None:
            deadline.abort()
        return self.snapshot(task_id)

    def dismiss(self, task_id: str) -> None:
        with self._lock:
            run = self._runs.get(task_id)
            if run is None:
                raise KeyError(task_id)
            if run.task.status in ACTIVE:
                raise LoadRefused(409, "active", "載入工作還在進行，請等它結束或先取消")
            del self._runs[task_id]

    # --- the worker ---------------------------------------------------------------------

    def _log(self, run: _Run, message: str) -> None:
        """Called with the lock held."""
        run.log.append(f"{time.strftime('%H:%M:%S')} {message}")

    def _set_status(self, run: _Run, status: str) -> None:
        with self._lock:
            if run.cancel.is_set():
                raise _Cancelled
            run.task.status = status

    def _work(self, run: _Run) -> None:
        task = run.task
        with self._lock:
            task.started_at = utc_now()
        try:
            target = OllamaTarget(task.base_url)
            self._preread(run, target)
            self._check_gpu(run)
            self._load(run, target)
        except _Cancelled:
            self._finish(run, "cancelled")
        except _Failure as failure:
            self._finish(run, "cancelled" if run.cancel.is_set() else "failed", failure)
        except Exception as exc:  # noqa: BLE001 - a task must always end
            self._finish(run, "failed", _Failure("error", f"載入時發生未預期的錯誤：{exc}"))
        else:
            self._estimate(run)
            self._finish(run, "completed")

    def _finish(self, run: _Run, status: str, failure: _Failure | None = None) -> None:
        with self._lock:
            task = run.task
            run.deadline = None
            task.finished_at = utc_now()
            for step in (task.preread, task.load):
                if step["state"] == "running":
                    step["state"] = "cancelled" if status == "cancelled" else "failed"
            if task.preread["state"] == "pending":
                task.preread["state"] = "cancelled" if status == "cancelled" else "skipped"
            if task.load["state"] == "pending":
                task.load["state"] = "cancelled" if status == "cancelled" else "skipped"
            if status == "cancelled":
                if task.load["state"] == "unknown":
                    self._log(run, "已關閉 WebUI 的載入要求；Ollama 可能仍會把模型載入完成，之後可以重新整理清單確認，或按「卸載」")
                else:
                    self._log(run, "已取消，沒有請 Ollama 載入")
            elif failure is not None:
                task.error_kind, task.error = failure.kind, failure.message
                self._log(run, f"失敗：{failure.message}")
            else:
                self._log(run, "完成")
            task.status = status

    # step 1

    def _skip(self, run: _Run, reason: str, detail: str, **facts) -> None:
        with self._lock:
            run.task.preread.update(state="skipped", reason=reason, detail=detail, **facts)
            self._log(run, f"不先讀查表：{detail}")

    def _preread_failed(self, run: _Run, detail: str) -> None:
        with self._lock:
            run.task.preread.update(state="failed", reason="error", detail=detail)
            self._log(run, f"無法先讀查表：{detail}；仍會請 Ollama 載入")

    def _find_table(self, run: _Run, target: OllamaTarget) -> dict | None:
        """locate(), asking /api/show for the FROM lines only when no manifest
        names the model."""
        name = run.task.name
        if manifest_digests(self.models_dir, name):
            return self.locate(name)
        deadline = _Deadline(self.show_timeout)
        deadline.step = "show"
        with self._lock:
            if run.cancel.is_set():
                raise _Cancelled
            run.deadline = deadline
        try:
            data = request_json(target, "POST", "/api/show", {"model": name}, deadline)
        except (OllamaUnreachable, OllamaAnswerError):
            if run.cancel.is_set():
                raise _Cancelled from None
            return None
        finally:
            with self._lock:
                run.deadline = None
        return self.locate(name, modelfile_blob_digests(data.get("modelfile")))

    def _preread(self, run: _Run, target: OllamaTarget) -> None:
        """Step 1. Raises only _Cancelled: every failure is recorded and the load goes on."""
        task = run.task
        if not task.preread_enabled:
            self._skip(run, "disabled", "設定為載入時不先讀查表")
            return
        state = self.models_dir_state()
        if not state["reachable"]:
            self._skip(run, "models_dir", f"WebUI 讀不到 Ollama 的模型檔（{state['detail']}）",
                       dir_reason=state["reason"])
            return
        try:
            found = self._find_table(run, target)
        except _Cancelled:
            raise
        except GGUFError as exc:
            self._preread_failed(run, f"模型檔的 GGUF 標頭無法讀取：{exc}")
            return
        except OSError as exc:
            self._preread_failed(run, f"無法讀取模型檔：{exc.strerror or exc}")
            return
        except Exception as exc:  # noqa: BLE001 - step 1 never stops the load
            self._preread_failed(run, str(exc))
            return
        if found is None:
            self._skip(run, "not_found", "在 OLLAMA_MODELS_DIR 裡找不到這個模型的模型檔")
            return
        header = found["header"]
        digest = found["digest"]
        with self._lock:
            run.path = found["path"]
            run.ranges = merged_ranges(header["tables"])
            task.preread.update(blob=digest[:12], tables=self._table_summary(header)["tensors"],
                                bytes_total=sum(length for _start, length in run.ranges))
        if not run.ranges:
            self._skip(run, "no_table", "這個模型沒有查表")
            return
        total = task.preread["bytes_total"]
        with self._lock:
            self._log(run, f"查表 {', '.join(table['name'] for table in header['tables'])}，共 {_gib(total)}"
                           f"（模型檔 {digest[:12]}，找到的方式：{'manifest' if found['source'] == 'manifest' else '/api/show'}）")
        lock = self._blob_lock(digest)
        waited_since = None
        while not lock.acquire(timeout=0.2):
            if run.cancel.is_set():
                raise _Cancelled
            if waited_since is None:
                waited_since = time.monotonic()
                self._set_status(run, "waiting")
                with self._lock:
                    reader = self._blob_readers.get(digest, "另一個載入工作")
                    self._log(run, f"等待 {reader} 的載入工作讀完同一個模型檔")
        try:
            with self._lock:
                self._blob_readers[digest] = task.name
                done = self._blob_read.get(digest)
            if waited_since is not None and done is not None and done[0] >= waited_since:
                with self._lock:
                    task.preread.update(state="skipped", reason="shared", bytes_done=0, shared_with=done[1],
                                        detail=f"{done[1]} 的載入工作剛讀完同一個模型檔")
                    self._log(run, f"不必再讀：{done[1]} 的載入工作剛讀完同一個模型檔")
                return
            memory = self._memory() or {}
            available, limit = memory.get("available"), memory.get("limit")
            need = total + MEMORY_RESERVE
            facts = {"available": available, "limit": limit, "needed": need, "reserve": MEMORY_RESERVE}
            if limit is not None and limit < need:
                self._skip(run, "memory_limit",
                           f"WebUI 容器的記憶體上限 {_gib(limit)} 放不下 {_gib(total)} 的查表（另外保留 {_gib(MEMORY_RESERVE)}）",
                           memory=facts)
                return
            if available is not None and available < need:
                self._skip(run, "memory",
                           f"可用記憶體 {_gib(available)} 不夠放 {_gib(total)} 的查表（另外保留 {_gib(MEMORY_RESERVE)}）",
                           memory=facts)
                return
            self._read(run)
            with self._lock:
                self._blob_read[digest] = (time.monotonic(), task.name)
        except (OSError, ValueError) as exc:
            self._preread_failed(run, f"讀取模型檔失敗：{getattr(exc, 'strerror', None) or exc}")
        finally:
            with self._lock:
                self._blob_readers.pop(digest, None)
            lock.release()

    def _blob_lock(self, digest: str) -> threading.Lock:
        with self._lock:
            return self._blob_locks.setdefault(digest, threading.Lock())

    def _read(self, run: _Run) -> None:
        """Read the ranges in order through one buffer; cancel between chunks."""
        task = run.task
        self._set_status(run, "reading")
        started = time.monotonic()
        with self._lock:
            task.preread.update(state="running", bytes_done=0)
            run.read_started = started
            run.samples.clear()
            run.samples.append((started, 0))
            self._log(run, "開始讀取查表")
        buffer = bytearray(min(self.chunk_bytes, max(length for _start, length in run.ranges)))
        view = memoryview(buffer)
        descriptor = os.open(run.path, os.O_RDONLY)
        try:
            if hasattr(os, "posix_fadvise"):
                for start, length in run.ranges:
                    os.posix_fadvise(descriptor, start, length, os.POSIX_FADV_SEQUENTIAL)
            for start, length in run.ranges:
                position, end = start, start + length
                while position < end:
                    if run.cancel.is_set():
                        raise _Cancelled
                    want = min(len(buffer), end - position)
                    if hasattr(os, "preadv"):
                        got = os.preadv(descriptor, [view[:want]], position)
                    else:  # pragma: no cover - Linux has preadv
                        got = len(os.pread(descriptor, want, position))
                    if got <= 0:
                        raise ValueError("模型檔比標頭所說的短")
                    position += got
                    now = time.monotonic()
                    with self._lock:
                        task.preread["bytes_done"] += got
                        run.samples.append((now, task.preread["bytes_done"]))
                        while len(run.samples) > 2 and now - run.samples[0][0] > RATE_WINDOW:
                            run.samples.popleft()
        finally:
            view.release()
            os.close(descriptor)
        seconds = time.monotonic() - started
        with self._lock:
            task.preread.update(state="done", seconds=round(seconds, 1))
            speed = task.preread["bytes_done"] / seconds if seconds > 0 else 0
            self._log(run, f"查表已讀完：{_gib(task.preread['bytes_done'])}，{seconds:.1f} 秒"
                           f"（約 {speed / (1 << 20):.0f} MiB/s）")

    # step 2

    def _check_gpu(self, run: _Run) -> None:
        """A GPU task may have started while the table was read."""
        if run.task.confirm_gpu:
            return
        jobs = [str(job) for job in (self._gpu_busy() or [])]
        if jobs:
            raise _Failure(
                "gpu_busy",
                "讀取查表期間開始了使用 GPU 的工作（" + "、".join(jobs) + "），沒有請 Ollama 載入；"
                "確定要載入請再按一次「載入」並確認",
            )

    def _load(self, run: _Run, target: OllamaTarget) -> None:
        task = run.task
        self._set_status(run, "loading")
        payload: dict = {"model": task.name, "stream": False}
        if run.keep_alive is not None:
            payload["keep_alive"] = run.keep_alive
        if task.num_ctx:
            payload["options"] = {"num_ctx": task.num_ctx}
        deadline = _Deadline(self.timeouts["load"])
        deadline.step = "load"
        started = time.monotonic()
        with self._lock:
            if run.cancel.is_set():
                raise _Cancelled
            run.deadline = deadline
            run.load_started = started
            task.load["state"] = "running"
            self._log(run, f"請 Ollama 載入 {task.name}（最多等 {self.timeouts['load']:g} 秒）")
        try:
            status, body = exchange(target, "POST", "/api/generate", payload, deadline, MAX_ANSWER_BYTES)
        except OllamaUnreachable as exc:
            sent = deadline.phase in ("send", "receive")
            with self._lock:
                run.deadline = None
                task.load["seconds"] = round(time.monotonic() - started, 1)
                if run.cancel.is_set():
                    task.load.update(state="unknown" if sent else "cancelled", reason="cancelled")
            if run.cancel.is_set():
                raise _Cancelled from None
            if sent:
                with self._lock:
                    task.load.update(state="unknown", reason="timeout" if exc.reason == "timeout" else "disconnected")
                if exc.reason == "timeout":
                    raise _Failure(
                        "load_timeout",
                        f"Ollama 在 {self.timeouts['load']:g} 秒內沒有回報載入完成，WebUI 已關閉要求；"
                        "Ollama 可能仍在載入，稍後重新整理清單確認（等待時間可用 OLLAMA_LOAD_TIMEOUT 調整）",
                    ) from None
                raise _Failure("disconnected", f"已送出載入要求，但與 Ollama 的連線中斷了（{exc.message}）；"
                                               "請重新整理清單確認模型是否已載入") from None
            raise _Failure("ollama_unreachable", f"找不到 Ollama：{exc.message}") from None
        except OllamaAnswerError as exc:
            with self._lock:
                run.deadline = None
            raise _Failure("ollama_error", f"Ollama 的回應無法辨識：{exc.message}") from None
        seconds = time.monotonic() - started
        with self._lock:
            run.deadline = None
            task.load["seconds"] = round(seconds, 1)
        raw = _error_text(body)
        if status == 404:
            raise _Failure("not_found", f"Ollama 上沒有這個模型：{raw or task.name}")
        if not 200 <= status < 300:
            raise _Failure("ollama_error", f"Ollama 無法載入模型（HTTP {status}）{'：' + raw if raw else ''}")
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            data = None
        if not isinstance(data, dict):
            raise _Failure("ollama_error", "/api/generate 的回應不是 JSON，這個位址上可能不是 Ollama")
        if data.get("error"):
            raise _Failure("ollama_error", f"Ollama 無法載入模型：{_string(data.get('error'))}")
        done_reason = _string(data.get("done_reason"), 40)
        with self._lock:
            task.load.update(state="done", done_reason=done_reason)
            self._log(run, f"Ollama 已載入 {task.name}，{seconds:.1f} 秒"
                           + (f"（done_reason：{done_reason}）" if done_reason else ""))

    def _estimate(self, run: _Run) -> None:
        """After a load: how much of the table is in memory now. Never raises."""
        try:
            if run.path is None and self.models_dir_state()["reachable"]:
                found = self.locate(run.task.name)
                if found is not None:
                    run.path, run.ranges = found["path"], merged_ranges(found["header"]["tables"])
            if run.path is None or not run.ranges:
                return
            result = probe_residency(run.path, run.ranges, self.probe_samples)
        except Exception as exc:  # noqa: BLE001 - only an estimate
            with self._lock:
                self._log(run, f"無法估計查表是否在記憶體中：{exc}")
            return
        with self._lock:
            run.task.residency = result
            self._log(run, residency_text(result))

    # --- unload -------------------------------------------------------------------------

    async def unload(self, base_url: str | None, name: str) -> tuple[int, dict]:
        """Ask Ollama to unload a model (keep_alive 0). Returns the HTTP status and body."""
        target = self.target(base_url)
        name = validate_model_name(name)
        started = time.monotonic()
        key = canonical_model_name(name)

        def outcome() -> dict:
            return {"name": name, "base_url": target.url, "timeout": self.timeouts["unload"],
                    "elapsed_ms": round((time.monotonic() - started) * 1000)}

        with self._lock:
            loading = self._active((target.address, key))
        if loading is not None:
            return 409, {"status": "loading", **outcome(),
                         "detail": f"{loading.task.name} 正在載入，請等載入結束或先取消"}
        reason = self._others_in_use().get(key)
        if reason:
            return 409, {"status": "in_use", "detail": reason, **outcome()}
        deadline = _Deadline(self.timeouts["unload"])
        deadline.step = "unload"

        def work(limit: _Deadline) -> tuple[int, bytes]:
            return exchange(target, "POST", "/api/generate", {"model": name, "keep_alive": 0, "stream": False},
                            limit, MAX_ANSWER_BYTES)

        try:
            status, body = await _bounded(work, deadline)
        except OllamaUnreachable as exc:
            if deadline.phase in ("send", "receive"):
                return 504, {"status": "unknown", "reason": exc.reason, "message": exc.message, **outcome(),
                             "detail": f"已送出卸載要求，但沒有收到 Ollama 的確認（{exc.message}）；請重新整理清單確認"}
            return 503, {"status": "unreachable", "reason": exc.reason, "message": exc.message, **outcome(),
                         "detail": f"找不到 Ollama：{exc.message}"}
        except OllamaAnswerError as exc:
            return 502, {"status": "error", "http_status": exc.http_status, "message": exc.message, **outcome(),
                         "detail": f"Ollama 的回應無法辨識：{exc.message}"}
        raw = _error_text(body)
        if status == 404:
            return 404, {"status": "not_found", **outcome(), "detail": f"Ollama 上沒有這個模型：{raw or name}"}
        if not 200 <= status < 300:
            return 502, {"status": "error", "http_status": status, **outcome(),
                         "detail": f"Ollama 無法卸載模型（HTTP {status}）{'：' + raw if raw else ''}"}
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            data = {}
        done_reason = _string(data.get("done_reason"), 40) if isinstance(data, dict) else None
        return 200, {"status": "ok", "done_reason": done_reason, **outcome()}
