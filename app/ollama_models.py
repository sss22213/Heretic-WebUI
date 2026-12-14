# SPDX-License-Identifier: AGPL-3.0-or-later

"""List, inspect, rename and delete the models of an Ollama server without ever waiting long.

The model manager on the Ollama page talks to a server that may be slow, down,
behind a name that does not resolve, or not Ollama at all, and none of that may
hang the WebUI. Every call runs in a worker thread under one overall deadline:

- connecting, sending and every read wait at most for what is left of the
  deadline, and the read loop checks it between reads, so a server that never
  answers, or trickles bytes forever, is cut off when the deadline passes;
- name resolution (getaddrinfo) cannot be interrupted, so the endpoint stops
  waiting at the deadline and leaves the worker to finish on its own; while such
  a worker is still stuck, every further call to that address answers "not
  reachable" at once instead of starting another worker;
- endpoints await the worker without holding a thread of their own, the same
  question to the same address shares one worker, and when the workers are all
  busy a call answers at once rather than queueing.

Ollama has no rename. A rename is /api/copy to the new name (only a second
manifest over the same blobs, so it takes no disk) and then /api/delete of the
old name, both under the one deadline. Which request the worker had reached when
something failed tells whether the model is untouched, may exist under the new
name too, or exists under the new name and perhaps still the old one.

`OllamaClient` in ollama_import.py is not used: its socket timeout bounds each
read rather than the whole call, and its default (a day) is meant for blob uploads.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import math
import os
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable
from urllib.parse import quote, urlsplit

from .ollama_import import ollama_model_name_error

DEFAULT_TIMEOUTS = {"list": 5.0, "show": 8.0, "delete": 30.0, "rename": 30.0}
TIMEOUT_VARIABLES = {
    "list": "OLLAMA_MANAGER_LIST_TIMEOUT",
    "show": "OLLAMA_MANAGER_SHOW_TIMEOUT",
    "delete": "OLLAMA_MANAGER_DELETE_TIMEOUT",
    "rename": "OLLAMA_MANAGER_RENAME_TIMEOUT",
}
TIMEOUT_RANGE = (0.5, 600.0)
# Workers that may be talking to Ollama at once, in all and per address. A
# worker lives at most until its deadline unless name resolution holds it.
MAX_WORKERS = 6
MAX_WORKERS_PER_ADDRESS = 3
# How long past its deadline an endpoint waits for the worker's own answer,
# which says where it stopped, before giving up on it.
WAIT_GRACE = 0.25
# A worker still running this long past its deadline is stuck where it cannot
# be interrupted, and its address counts as not reachable until it ends.
STUCK_AFTER = 1.0
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024
# Characters returned of a template, system prompt, license or parameter block.
TEXT_LIMIT = 4000
# Characters returned of any other string Ollama sends (names excepted: a
# delete must be able to name the model exactly).
SHORT_TEXT_LIMIT = 300
MODEL_NAME_LIMIT = 500
# Ollama's rule for each part of a name (types/model/name.go isValidPart): an
# ASCII letter, digit or "_", then those, "-" and "."; a namespace takes no ".".
NAME_PART_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")

PHASE_LABELS = {
    "resolve": "解析主機名稱",
    "connect": "連線",
    "tls": "TLS 交握",
    "send": "送出要求",
    "receive": "等待回應",
}


def timeouts_from_env(environ=None) -> dict[str, float]:
    """The deadline of each kind of call, in seconds, from the environment."""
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
        timeouts[kind] = min(max(value, TIMEOUT_RANGE[0]), TIMEOUT_RANGE[1])
    return timeouts


class OllamaUnreachable(Exception):
    """Nothing usable came back: no connection, no answer in time, or a cut-off one."""

    def __init__(self, reason: str, message: str, error: str = "", phase: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.error = error
        self.phase = phase


class OllamaAnswerError(Exception):
    """Something answered, but with an HTTP error or with something other than JSON."""

    def __init__(self, message: str, http_status: int | None = None, error: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.http_status = http_status
        self.error = error


class Refused(Exception):
    """The manager declines a delete or rename: the endpoint's HTTP status and answer."""

    def __init__(self, status_code: int, status: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.status = status
        self.message = message


class OllamaTarget:
    """A validated Ollama API address."""

    def __init__(self, base_url: str) -> None:
        url = (base_url or "").strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise ValueError("Ollama API 位址必須以 http:// 或 https:// 開頭")
        if any(ord(character) <= 0x20 or ord(character) == 0x7F for character in url):
            raise ValueError("Ollama API 位址不可包含空白或控制字元")
        parsed = urlsplit(url)
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError("Ollama API 位址的 port 無效") from exc
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Ollama API 位址必須是有效的 http 或 https URL")
        self.url = url
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        default_port = 443 if parsed.scheme == "https" else 80
        self.port = port or default_port
        self.prefix = quote(parsed.path.rstrip("/"), safe="/%:@!$&'()*+,;=-._~")
        bracketed = f"[{self.host}]" if ":" in self.host else self.host
        self.host_header = bracketed if self.port == default_port else f"{bracketed}:{self.port}"
        # One spelling per server, so the same question shares one worker.
        self.address = f"{self.scheme}://{bracketed}:{self.port}{self.prefix}"


def validate_model_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("請指定模型名稱")
    if len(name) > MODEL_NAME_LIMIT:
        raise ValueError(f"模型名稱不可超過 {MODEL_NAME_LIMIT} 字元")
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in name):
        raise ValueError("模型名稱不可包含控制字元")
    return name


def validate_new_model_name(value) -> str:
    """The name a model is renamed to, stripped; ValueError in zh-TW for a name
    Ollama would refuse.

    A registry host with a port (localhost:5000/...) is refused too: the ":"
    only separates the tag here, as in ollama_model_name_error.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError("請輸入新的模型名稱")
    name = validate_model_name(value.strip())
    error = ollama_model_name_error(name)
    if error:
        raise ValueError(error)
    body, colon, tag = name.partition(":")
    if colon and not tag:
        # ollama_model_name_error skips an empty tag; Ollama refuses "model:".
        raise ValueError("Ollama 名稱不可包含空白的段（連續的 / 或 :）")
    if "/" in tag:
        raise ValueError("名稱中的 : 只能用在最後一段，分隔模型名與 tag")
    parts = body.split("/")  # one to three parts, none empty: checked above
    labels = ("registry 主機", "namespace", "模型名")[-len(parts):]
    for label, part in [*zip(labels, parts), *([("tag", tag)] if colon else [])]:
        if not NAME_PART_PATTERN.fullmatch(part):
            raise ValueError(f"{label}「{part}」只能包含英文字母、數字、_、. 與 -，並以字母、數字或 _ 開頭")
        if label == "namespace" and "." in part:
            raise ValueError(f"namespace「{part}」不可包含 .（Ollama 只允許模型名與 tag 有 .）")
    return name


def canonical_model_name(name: str) -> str:
    """A model name as Ollama compares it: case aside, with ":latest" and the
    default registry and namespace implied."""
    value = name.strip().casefold()
    value = value.removeprefix("registry.ollama.ai/")
    if value.startswith("library/") and "/" not in value[len("library/"):]:
        value = value[len("library/"):]
    if ":" not in value.rsplit("/", 1)[-1]:
        value += ":latest"
    return value


class _Deadline:
    """One worker's deadline and open socket, so the waiting side can cut it off."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.expires = time.monotonic() + seconds
        self.phase = "resolve"
        # Which request of a multi-request call is under way.
        self.step = ""
        self._lock = threading.Lock()
        self._socket: socket.socket | None = None
        self._aborted = False

    @property
    def aborted(self) -> bool:
        return self._aborted

    def remaining(self) -> float:
        left = self.expires - time.monotonic()
        if self._aborted or left <= 0:
            raise self.timeout()
        return left

    def timeout(self) -> OllamaUnreachable:
        return OllamaUnreachable(
            "timeout",
            f"Ollama 在 {self.seconds:g} 秒內沒有回應（停在：{PHASE_LABELS.get(self.phase, self.phase)}）",
            phase=self.phase,
        )

    def attach(self, sock: socket.socket) -> None:
        with self._lock:
            self._socket = sock
            aborted = self._aborted
        if aborted:
            raise self.timeout()

    def detach(self, sock: socket.socket) -> None:
        with self._lock:
            if self._socket is sock:
                self._socket = None

    def abort(self) -> None:
        """Wake the worker out of whatever socket call it is in."""
        with self._lock:
            self._aborted = True
            sock = self._socket
        if sock is not None:
            try:
                # socket.socket's own shutdown also for an SSLSocket: it acts on
                # the descriptor and leaves the TLS state the worker reads alone.
                socket.socket.shutdown(sock, socket.SHUT_RDWR)
            except OSError:
                pass


def _resolve(host: str, port: int) -> list:
    """Name resolution: blocking and not interruptible (see the module docstring)."""
    return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)


def _connect(addresses: list, deadline: _Deadline) -> socket.socket:
    failure: tuple[str, str, str] | None = None
    for index, (family, kind, proto, _name, address) in enumerate(addresses):
        last = index == len(addresses) - 1
        try:
            # Fails without a free descriptor (EMFILE) or for a family the
            # kernel lacks (IPv6 disabled): that address is unusable, not a crash.
            sock = socket.socket(family, kind, proto)
        except OSError as exc:
            failure = ("network", f"無法建立連線：{exc.strerror or exc}", str(exc))
            continue
        try:
            deadline.attach(sock)
            # Leave the later addresses (IPv4 after IPv6) a share of the time.
            sock.settimeout(deadline.remaining() / (len(addresses) - index))
            sock.connect(address)
            return sock
        except OllamaUnreachable:
            deadline.detach(sock)
            sock.close()
            raise
        except TimeoutError:
            failure = ("timeout", "連線逾時", "timed out")
        except ConnectionRefusedError as exc:
            failure = ("refused", "連線被拒絕（該位址與連接埠上沒有服務）", str(exc))
        except OSError as exc:
            failure = ("network", f"無法連線：{exc.strerror or exc}", str(exc))
        deadline.detach(sock)
        sock.close()
        if deadline.aborted or (last and failure[0] == "timeout"):
            raise deadline.timeout()
    if failure is None:
        raise OllamaUnreachable("dns", "主機名稱沒有可用的位址", phase="resolve")
    if failure[0] == "timeout":
        raise deadline.timeout()
    raise OllamaUnreachable(failure[0], failure[1], failure[2], "connect")


CHUNK_SIZE_LINE = re.compile(rb"[0-9a-fA-F]{1,16}")


class _ResponseReader:
    """An HTTP/1.x response, read as it arrives, up to a size limit."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.buffer = bytearray()
        self.position = 0
        self.status: int | None = None
        self.headers: dict[str, str] = {}
        self.framing = "eof"
        self.length = 0
        self.body = bytearray()
        self.complete = False

    def feed(self, chunk: bytes) -> None:
        self.buffer += chunk
        if len(self.buffer) > self.max_bytes:
            raise OllamaAnswerError(f"回應超過 {self.max_bytes // (1024 * 1024)} MB 上限")
        if self.status is None:
            end = self.buffer.find(b"\r\n\r\n")
            if end < 0:
                if len(self.buffer) > MAX_HEADER_BYTES:
                    raise OllamaAnswerError("回應的標頭過長，不是 Ollama 的回應")
                return
            self._parse_head(bytes(self.buffer[:end]))
            self.position = end + 4
        self._advance()

    def _parse_head(self, head: bytes) -> None:
        lines = head.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ", 2)
        if len(parts) < 2 or not parts[0].startswith("HTTP/1.") or not re.fullmatch(r"\d{3}", parts[1]):
            raise OllamaAnswerError("回應不是 HTTP，不是 Ollama 的回應", error=lines[0][:200])
        self.status = int(parts[1])
        for line in lines[1:]:
            name, separator, value = line.partition(":")
            if separator:
                self.headers[name.strip().lower()] = value.strip()
        if self.status in (204, 304):
            self.framing, self.length = "length", 0
        elif "chunked" in self.headers.get("transfer-encoding", "").lower():
            self.framing = "chunked"
        elif "content-length" in self.headers:
            value = self.headers["content-length"]
            if not value.isdigit():
                raise OllamaAnswerError("回應的 Content-Length 無效", self.status)
            self.framing, self.length = "length", int(value)

    def _advance(self) -> None:
        if self.framing == "length":
            if len(self.buffer) - self.position >= self.length:
                self.body = self.buffer[self.position:self.position + self.length]
                self.complete = True
        elif self.framing == "chunked":
            while True:
                line_end = self.buffer.find(b"\r\n", self.position)
                if line_end < 0:
                    if len(self.buffer) - self.position > 1024:
                        raise OllamaAnswerError("回應的 chunked 編碼錯誤", self.status)
                    return
                size_text = bytes(self.buffer[self.position:line_end]).split(b";", 1)[0].strip()
                if not CHUNK_SIZE_LINE.fullmatch(size_text):
                    raise OllamaAnswerError("回應的 chunked 編碼錯誤", self.status)
                size = int(size_text, 16)
                if size == 0:
                    self.complete = True
                    return
                start = line_end + 2
                if len(self.buffer) < start + size + 2:
                    return
                self.body += self.buffer[start:start + size]
                self.position = start + size + 2

    def finish(self) -> None:
        """The server closed the connection."""
        if self.status is None:
            if not self.buffer:
                raise OllamaUnreachable(
                    "closed", "連線建立後，伺服器沒有回應就關閉了連線", phase="receive"
                )
            raise OllamaUnreachable("network", "回應標頭還沒傳完，連線就被關閉了", phase="receive")
        if self.framing == "eof":
            self.body = self.buffer[self.position:]
            self.complete = True
        elif not self.complete:
            raise OllamaUnreachable("network", "回應還沒傳完，連線就被關閉了", phase="receive")


def exchange(
    target: OllamaTarget,
    method: str,
    path: str,
    payload: dict | None,
    deadline: _Deadline,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> tuple[int, bytes]:
    """One HTTP request, all of it within the deadline except name resolution."""
    deadline.phase = "resolve"
    deadline.remaining()
    try:
        addresses = _resolve(target.host, target.port)
    except socket.gaierror as exc:
        raise OllamaUnreachable("dns", f"無法解析主機名稱 {target.host}", str(exc), "resolve") from None
    except (OSError, UnicodeError) as exc:
        raise OllamaUnreachable("dns", f"無法解析主機名稱 {target.host}", str(exc), "resolve") from None
    deadline.remaining()
    deadline.phase = "connect"
    sock = _connect(addresses, deadline)
    try:
        if target.scheme == "https":
            deadline.phase = "tls"
            sock.settimeout(deadline.remaining())
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=target.host)
            deadline.attach(sock)
        deadline.phase = "send"
        body = b"" if payload is None else json.dumps(payload).encode("utf-8")
        head = [
            f"{method} {target.prefix}{path} HTTP/1.1",
            f"Host: {target.host_header}",
            "User-Agent: heretic-webui",
            "Accept: application/json",
            "Connection: close",
            f"Content-Length: {len(body)}",
        ]
        if payload is not None:
            head.append("Content-Type: application/json")
        sock.settimeout(deadline.remaining())
        sock.sendall(("\r\n".join(head) + "\r\n\r\n").encode("ascii") + body)
        deadline.phase = "receive"
        reader = _ResponseReader(max_bytes)
        while not reader.complete:
            sock.settimeout(deadline.remaining())
            chunk = sock.recv(65536)
            if deadline.aborted:
                raise deadline.timeout()
            if not chunk:
                reader.finish()
                break
            reader.feed(chunk)
        return reader.status or 0, bytes(reader.body)
    except (OllamaUnreachable, OllamaAnswerError):
        raise
    except TimeoutError:
        raise deadline.timeout() from None
    except ssl.SSLError as exc:
        if deadline.aborted:
            raise deadline.timeout() from None
        raise OllamaAnswerError(f"TLS 連線失敗：{exc}", error=str(exc)) from None
    except OSError as exc:
        if deadline.aborted:
            raise deadline.timeout() from None
        raise OllamaUnreachable(
            "network", f"連線中斷：{exc.strerror or exc}", str(exc), deadline.phase
        ) from None
    finally:
        deadline.detach(sock)
        sock.close()


def _error_text(body: bytes) -> str:
    text = body[:65536].decode("utf-8", "replace").strip()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("error"), str):
        return data["error"][:SHORT_TEXT_LIMIT]
    return text[:SHORT_TEXT_LIMIT]


def check_answer(status: int, body: bytes) -> None:
    if not 200 <= status < 300:
        message = _error_text(body)
        raise OllamaAnswerError(
            f"Ollama 回應 HTTP {status}" + (f"：{message}" if message else ""), status, message
        )


def request_json(
    target: OllamaTarget, method: str, path: str, payload: dict | None, deadline: _Deadline
) -> dict:
    status, body = exchange(target, method, path, payload, deadline)
    check_answer(status, body)
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise OllamaAnswerError(
            f"{path} 的回應不是 JSON，這個位址上可能不是 Ollama",
            status,
            body[:200].decode("utf-8", "replace"),
        ) from None
    if not isinstance(data, dict):
        raise OllamaAnswerError(f"{path} 的回應不是 JSON 物件，這個位址上可能不是 Ollama", status)
    return data


def _string(value, limit: int | None = SHORT_TEXT_LIMIT) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    text = str(value)
    if not text:
        return None
    return text if limit is None else text[:limit]


def _strings(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [text for text in (_string(item, 80) for item in value[:50]) if text]


def _integer(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return None


def _long_text(value) -> dict | None:
    if isinstance(value, list):
        value = "\n\n".join(str(item) for item in value if isinstance(item, (str, int, float)))
    if not isinstance(value, str) or not value.strip():
        return None
    return {"text": value[:TEXT_LIMIT], "truncated": len(value) > TEXT_LIMIT, "length": len(value)}


def summarize_models(
    tags: list, running: list | None, version: str | None, in_use: dict[str, str]
) -> dict:
    """The models of /api/tags, each with its /api/ps state, and their totals."""
    loaded_by_name: dict[str, dict] = {}
    loaded_by_digest: dict[str, dict] = {}
    for item in running or []:
        if not isinstance(item, dict):
            continue
        for key in (item.get("name"), item.get("model")):
            if isinstance(key, str) and key:
                loaded_by_name.setdefault(key, item)
        if isinstance(item.get("digest"), str) and item["digest"]:
            loaded_by_digest.setdefault(item["digest"], item)
    models = []
    for item in tags:
        if not isinstance(item, dict):
            continue
        name = _string(item.get("name") or item.get("model"), None)
        if not name:
            continue
        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        digest = _string(item.get("digest"), 200)
        loaded = (
            loaded_by_name.get(name)
            or loaded_by_name.get(_string(item.get("model"), None) or "")
            or (loaded_by_digest.get(digest) if digest else None)
        )
        models.append({
            "name": name,
            "size": _integer(item.get("size")),
            "modified_at": _string(item.get("modified_at")),
            "digest": digest,
            "short_digest": digest.split(":")[-1][:12] if digest else None,
            "family": _string(details.get("family")),
            "families": _strings(details.get("families")),
            "parameter_size": _string(details.get("parameter_size")),
            "quantization_level": _string(details.get("quantization_level")),
            "format": _string(details.get("format")),
            "parent_model": _string(details.get("parent_model")),
            "context_length": _integer(details.get("context_length")),
            "capabilities": _strings(item.get("capabilities")),
            "remote_host": _string(item.get("remote_host")),
            "loaded": loaded is not None,
            "size_vram": _integer(loaded.get("size_vram")) if loaded else None,
            "expires_at": _string(loaded.get("expires_at")) if loaded else None,
            "loaded_context_length": _integer(loaded.get("context_length")) if loaded else None,
            "in_use": in_use.get(canonical_model_name(name)),
        })
    return {
        "status": "ok",
        "version": version,
        "count": len(models),
        "total_size": sum(model["size"] or 0 for model in models),
        "loaded_count": sum(model["loaded"] for model in models),
        "vram_total": sum(model["size_vram"] or 0 for model in models),
        "models": models,
    }


MODELFILE_BLOB = re.compile(r"/blobs/sha256-([0-9a-f]{64})\b")


def modelfile_blob_digests(modelfile) -> list[str]:
    """The blobs the FROM lines of /api/show's modelfile name (hex digests), in
    order: a vision model names its weights and its projector."""
    if not isinstance(modelfile, str):
        return []
    digests: list[str] = []
    for line in modelfile.splitlines()[:2000]:
        if not line.lstrip().upper().startswith("FROM "):
            continue
        for digest in MODELFILE_BLOB.findall(line):
            if digest not in digests:
                digests.append(digest)
    return digests[:8]


def summarize_show(name: str, data: dict) -> dict:
    """What /api/show says of one model, long texts cut to TEXT_LIMIT."""
    details = data.get("details") if isinstance(data.get("details"), dict) else {}
    info = data.get("model_info") if isinstance(data.get("model_info"), dict) else {}
    architecture = _string(info.get("general.architecture"), 80)

    def info_value(key: str):
        return info.get(f"{architecture}.{key}") if architecture else None

    base_models = []
    for index in range(min(_integer(info.get("general.base_model.count")) or 0, 10)):
        base = _string(info.get(f"general.base_model.{index}.name"))
        organization = _string(info.get(f"general.base_model.{index}.organization"))
        if base:
            base_models.append(f"{organization}/{base}" if organization else base)
    return {
        "status": "ok",
        "name": name,
        "architecture": architecture,
        "basename": _string(info.get("general.basename")),
        "parameter_count": _integer(info.get("general.parameter_count")),
        "context_length": _integer(info_value("context_length")),
        "serving_context_length": _integer(data.get("serving_context_length")),
        "embedding_length": _integer(info_value("embedding_length")),
        "capabilities": _strings(data.get("capabilities")),
        "family": _string(details.get("family")),
        "families": _strings(details.get("families")),
        "format": _string(details.get("format")),
        "parameter_size": _string(details.get("parameter_size")),
        "quantization_level": _string(details.get("quantization_level")),
        "parent_model": _string(details.get("parent_model")),
        "base_models": base_models,
        "modified_at": _string(data.get("modified_at")),
        "has_projector": bool(data.get("projector_info")),
        "renderer": _string(data.get("renderer"), 80),
        "parser": _string(data.get("parser"), 80),
        # Where the model file is when no manifest under OLLAMA_MODELS_DIR names it.
        "blob_digests": modelfile_blob_digests(data.get("modelfile")),
        "texts": {
            "parameters": _long_text(data.get("parameters")),
            "system": _long_text(data.get("system")),
            "template": _long_text(data.get("template")),
            "license": _long_text(data.get("license") or data.get("licenses")),
        },
    }


class _Worker:
    def __init__(self, kind: str, key: tuple, address: str, seconds: float) -> None:
        self.kind = kind
        self.key = key
        self.address = address
        self.deadline = _Deadline(seconds)
        self.future: concurrent.futures.Future = concurrent.futures.Future()

    def stuck(self) -> bool:
        return time.monotonic() > self.deadline.expires + STUCK_AFTER


class OllamaModelService:
    """The model manager's calls to Ollama, each with a hard overall deadline."""

    def __init__(
        self,
        default_base_url: str,
        timeouts: dict[str, float] | None = None,
        in_use: Callable[[], dict[str, str]] | None = None,
        max_workers: int = MAX_WORKERS,
        max_workers_per_address: int = MAX_WORKERS_PER_ADDRESS,
    ) -> None:
        self.default_base_url = default_base_url
        # A caller's own deadlines; a kind it leaves out keeps its default.
        self.timeouts = {**DEFAULT_TIMEOUTS, **timeouts} if timeouts else timeouts_from_env()
        self._in_use = in_use or dict
        self.max_workers = max_workers
        self.max_workers_per_address = max_workers_per_address
        self._lock = threading.Lock()
        self._workers: dict[tuple, _Worker] = {}

    def target(self, base_url: str | None) -> OllamaTarget:
        """The caller's address, or the server default; ValueError if invalid."""
        return OllamaTarget(base_url if (base_url or "").strip() else self.default_base_url)

    def in_use(self) -> dict[str, str]:
        """Model names a running WebUI task is creating or using, with what it is."""
        return {
            canonical_model_name(name): reason
            for name, reason in (self._in_use() or {}).items()
            if isinstance(name, str) and name.strip()
        }

    def live_workers(self) -> int:
        with self._lock:
            return len(self._workers)

    def _start(self, kind: str, target: OllamaTarget, key: tuple, work) -> _Worker:
        with self._lock:
            current = self._workers.get(key)
            if current is not None and time.monotonic() < current.deadline.expires:
                return current  # The same question is on its way: share its answer.
            same_address = [worker for worker in self._workers.values() if worker.address == target.address]
            stuck = next((worker for worker in same_address if worker.stuck()), None)
            if stuck is not None:
                raise OllamaUnreachable(
                    "stuck",
                    "上一次連線這個位址仍卡在無法中斷的步驟"
                    f"（{PHASE_LABELS.get(stuck.deadline.phase, stuck.deadline.phase)}），請稍後再試",
                    phase=stuck.deadline.phase,
                )
            if current is not None:
                # Past its deadline and about to end: its answer is the timeout.
                raise current.deadline.timeout()
            if len(same_address) >= self.max_workers_per_address or len(self._workers) >= self.max_workers:
                raise OllamaUnreachable("busy", "同時進行中的 Ollama 查詢已達上限，請稍後再試")
            worker = _Worker(kind, key, target.address, self.timeouts[kind])
            self._workers[key] = worker
        threading.Thread(target=self._run, args=(worker, work), name=f"ollama-{kind}", daemon=True).start()
        return worker

    def _run(self, worker: _Worker, work) -> None:
        try:
            result, error = work(worker.deadline), None
        except BaseException as exc:  # noqa: BLE001 - handed to the waiting endpoint
            result, error = None, exc
        with self._lock:
            if self._workers.get(worker.key) is worker:
                del self._workers[worker.key]
        if error is not None:
            worker.future.set_exception(error)
        else:
            worker.future.set_result(result)

    async def _wait(self, worker: _Worker):
        wait = worker.deadline.expires - time.monotonic() + WAIT_GRACE
        try:
            return await asyncio.wait_for(
                asyncio.shield(asyncio.wrap_future(worker.future)), timeout=max(wait, 0.01)
            )
        except TimeoutError:
            if worker.future.done():
                return worker.future.result()
            worker.deadline.abort()
            raise worker.deadline.timeout() from None

    def _outcome(self, target: OllamaTarget, kind: str, started: float) -> dict:
        return {
            "base_url": target.url,
            "timeout": self.timeouts[kind],
            "elapsed_ms": round((time.monotonic() - started) * 1000),
        }

    @staticmethod
    def _unreachable(exc: OllamaUnreachable) -> dict:
        return {
            "status": "unreachable",
            "reason": exc.reason,
            "phase": exc.phase,
            "message": exc.message,
            "error": exc.error,
        }

    @staticmethod
    def _answer_error(exc: OllamaAnswerError) -> dict:
        return {
            "status": "error",
            "http_status": exc.http_status,
            "message": exc.message,
            "error": exc.error,
        }

    async def list_models(self, base_url: str | None) -> dict:
        target = self.target(base_url)
        started = time.monotonic()

        def work(deadline: _Deadline) -> dict:
            deadline.step = "tags"
            tags = request_json(target, "GET", "/api/tags", None, deadline).get("models")
            if tags is None:
                tags = []
            if not isinstance(tags, list):
                raise OllamaAnswerError("/api/tags 的回應沒有模型清單，這個位址上可能不是 Ollama", 200)
            # The list is the answer; what is loaded and the version only add
            # to it, so their failure costs a warning, not the list.
            warnings, version, running = [], None, None
            for step in ("version", "ps"):
                deadline.step = step
                try:
                    data = request_json(target, "GET", f"/api/{step}", None, deadline)
                except (OllamaUnreachable, OllamaAnswerError) as exc:
                    warnings.append(f"/api/{step}：{exc.message}")
                    continue
                if step == "version":
                    version = _string(data.get("version"), 80)
                else:
                    running = data.get("models") if isinstance(data.get("models"), list) else []
            summary = summarize_models(tags, running, version, self.in_use())
            summary["loaded_known"] = running is not None
            summary["warnings"] = warnings
            return summary

        try:
            worker = self._start("list", target, ("list", target.address), work)
            result = await self._wait(worker)
        except OllamaUnreachable as exc:
            return {**self._unreachable(exc), **self._outcome(target, "list", started)}
        except OllamaAnswerError as exc:
            return {**self._answer_error(exc), **self._outcome(target, "list", started)}
        return {**result, **self._outcome(target, "list", started)}

    async def show_model(self, base_url: str | None, name: str) -> dict:
        target = self.target(base_url)
        name = validate_model_name(name)
        started = time.monotonic()

        def work(deadline: _Deadline) -> dict:
            deadline.step = "show"
            return summarize_show(name, request_json(target, "POST", "/api/show", {"model": name}, deadline))

        try:
            worker = self._start("show", target, ("show", target.address, name), work)
            result = await self._wait(worker)
        except OllamaUnreachable as exc:
            return {**self._unreachable(exc), "name": name, **self._outcome(target, "show", started)}
        except OllamaAnswerError as exc:
            return {**self._answer_error(exc), "name": name, **self._outcome(target, "show", started)}
        return {**result, **self._outcome(target, "show", started)}

    async def delete_model(self, base_url: str | None, name: str) -> tuple[int, dict]:
        """Delete a model whose name is exactly one Ollama lists right now.

        Returns the HTTP status for the endpoint and its body.
        """
        target = self.target(base_url)
        name = validate_model_name(name)
        started = time.monotonic()
        reason = self.in_use().get(canonical_model_name(name))
        if reason:
            return 409, {"status": "in_use", "detail": reason, "name": name,
                         **self._outcome(target, "delete", started)}

        def work(deadline: _Deadline) -> dict:
            deadline.step = "tags"
            tags = request_json(target, "GET", "/api/tags", None, deadline).get("models")
            entries = [item for item in tags if isinstance(item, dict)] if isinstance(tags, list) else []
            match = next((item for item in entries if name in (item.get("name"), item.get("model"))), None)
            if match is None:
                raise Refused(404, "not_found", f"Ollama 上沒有名稱完全相符的模型：{name}")
            # Checked again here: a task may have started since the request came in.
            reason = self.in_use().get(canonical_model_name(name))
            if reason:
                raise Refused(409, "in_use", reason)
            deadline.step = "delete"
            status, body = exchange(target, "DELETE", "/api/delete", {"model": name, "name": name}, deadline)
            check_answer(status, body)
            return {"status": "ok", "name": name, "size": _integer(match.get("size"))}

        worker = None
        try:
            worker = self._start("delete", target, ("delete", target.address, name), work)
            result = await self._wait(worker)
        except Refused as exc:
            return exc.status_code, {"status": exc.status, "detail": exc.message, "name": name,
                                     **self._outcome(target, "delete", started)}
        except OllamaUnreachable as exc:
            outcome = self._outcome(target, "delete", started)
            sent = (
                worker is not None
                and worker.deadline.step == "delete"
                and worker.deadline.phase in ("send", "receive")
            )
            if sent:
                return 504, {
                    **self._unreachable(exc), "status": "unknown", "name": name, **outcome,
                    "detail": f"已送出刪除要求，但沒有收到 Ollama 的確認（{exc.message}）；"
                              "請重新整理清單確認模型是否已刪除",
                }
            return 503, {**self._unreachable(exc), "name": name, **outcome,
                         "detail": f"找不到 Ollama：{exc.message}"}
        except OllamaAnswerError as exc:
            during = "刪除" if worker is not None and worker.deadline.step == "delete" else "取得模型清單"
            return 502, {**self._answer_error(exc), "name": name,
                         **self._outcome(target, "delete", started),
                         "detail": f"Ollama 在{during}時回應錯誤：{exc.message}"}
        return 200, {**result, **self._outcome(target, "delete", started)}

    async def rename_model(self, base_url: str | None, name: str, new_name: str) -> tuple[int, dict]:
        """Rename a model whose name is exactly one Ollama lists right now, to a
        name no listed model has: /api/copy, then /api/delete of the old name.

        Returns the HTTP status for the endpoint and its body.
        """
        target = self.target(base_url)
        name = validate_model_name(name)
        new_name = validate_new_model_name(new_name)
        source_key, target_key = canonical_model_name(name), canonical_model_name(new_name)
        if source_key == target_key:
            # Ollama would copy onto the model itself, and the delete would then remove it.
            raise ValueError("新名稱與目前名稱相同：Ollama 比對名稱時不分大小寫，沒寫 tag 視為 :latest，"
                             "只改大小寫或只加上、拿掉 :latest 不算改名")
        names = {"name": name, "new_name": new_name}
        started = time.monotonic()

        def in_use_reason() -> str | None:
            in_use = self.in_use()
            return in_use.get(source_key) or in_use.get(target_key)

        reason = in_use_reason()
        if reason:
            return 409, {"status": "in_use", "detail": reason, **names,
                         **self._outcome(target, "rename", started)}

        def work(deadline: _Deadline) -> dict:
            deadline.step = "tags"
            tags = request_json(target, "GET", "/api/tags", None, deadline).get("models")
            entries = [item for item in tags if isinstance(item, dict)] if isinstance(tags, list) else []
            match = next((item for item in entries if name in (item.get("name"), item.get("model"))), None)
            if match is None:
                raise Refused(404, "not_found", f"Ollama 上沒有名稱完全相符的模型：{name}")
            # /api/copy overwrites a model of the destination's name, matched as
            # canonical_model_name matches: such a name is refused, never replaced.
            taken = next((
                listed for item in entries for listed in (item.get("name"), item.get("model"))
                if isinstance(listed, str) and listed.strip() and canonical_model_name(listed) == target_key
            ), None)
            if taken is not None:
                raise Refused(409, "exists", f"Ollama 上已經有名為 {taken} 的模型（Ollama 比對名稱時不分大小寫，"
                                             "沒寫 tag 視為 :latest）；改名不會覆蓋既有的模型，請換一個名稱或先刪除它")
            # Checked again here: a task may have started since the request came in.
            reason = in_use_reason()
            if reason:
                raise Refused(409, "in_use", reason)
            deadline.step = "copy"
            status, body = exchange(
                target, "POST", "/api/copy", {"source": name, "destination": new_name}, deadline
            )
            check_answer(status, body)
            # From here on the model exists under the new name.
            deadline.step = "delete"
            status, body = exchange(target, "DELETE", "/api/delete", {"model": name, "name": name}, deadline)
            check_answer(status, body)
            return {"status": "ok", **names, "size": _integer(match.get("size"))}

        worker = None
        try:
            worker = self._start("rename", target, ("rename", target.address, name, new_name), work)
            result = await self._wait(worker)
        except Refused as exc:
            return exc.status_code, {"status": exc.status, "detail": exc.message, **names,
                                     **self._outcome(target, "rename", started)}
        except OllamaUnreachable as exc:
            outcome = self._outcome(target, "rename", started)
            step = worker.deadline.step if worker is not None else ""
            sent = worker is not None and worker.deadline.phase in ("send", "receive")
            if step == "delete":
                if sent:
                    detail = (f"模型已複製為新名稱 {new_name}，但刪除舊名稱 {name} 的要求沒有收到 Ollama 的確認"
                              f"（{exc.message}）；舊名稱可能已刪除，也可能還在，請重新整理清單，"
                              "若仍在可以從清單中刪除它（兩個名稱共用同一份模型檔，不多佔空間）")
                else:
                    detail = (f"模型已複製為新名稱 {new_name}，但無法送出刪除舊名稱 {name} 的要求"
                              f"（{exc.message}）；舊名稱沒有刪除，可以從清單中刪除它"
                              "（兩個名稱共用同一份模型檔，不多佔空間）")
                return 504, {**self._unreachable(exc), "status": "partial", **names, **outcome,
                             "detail": detail}
            if step == "copy" and sent:
                return 504, {
                    **self._unreachable(exc), "status": "unknown", **names, **outcome,
                    "detail": f"已送出複製要求，但沒有收到 Ollama 的確認（{exc.message}）；"
                              f"新名稱 {new_name} 可能已建立，也可能沒有，舊名稱 {name} 沒有刪除；"
                              "請重新整理清單確認",
                }
            return 503, {**self._unreachable(exc), **names, **outcome,
                         "detail": f"找不到 Ollama：{exc.message}"}
        except OllamaAnswerError as exc:
            outcome = self._outcome(target, "rename", started)
            step = worker.deadline.step if worker is not None else ""
            if step == "delete":
                return 502, {**self._answer_error(exc), "status": "partial", **names, **outcome,
                             "detail": f"模型已複製為新名稱 {new_name}，但 Ollama 在刪除舊名稱 {name} 時回應錯誤："
                                       f"{exc.message}；舊名稱沒有刪除，可以從清單中刪除它"
                                       "（兩個名稱共用同一份模型檔，不多佔空間）"}
            if step == "copy":
                detail = f"Ollama 在複製時回應錯誤：{exc.message}；模型沒有改名"
            else:
                detail = f"Ollama 在取得模型清單時回應錯誤：{exc.message}"
            return 502, {**self._answer_error(exc), **names, **outcome, "detail": detail}
        return 200, {**result, **self._outcome(target, "rename", started)}
