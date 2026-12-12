# SPDX-License-Identifier: AGPL-3.0-or-later

"""Push a model that is on the user's Ollama server to ollama.com.

What `ollama cp` and `ollama push` do by hand, as one background task:

1. /api/tags: the source must be a name the server lists exactly, and the
   target name must not already hold a different model (unless the user asks
   to overwrite it);
2. /api/me: which ollama.com account the server's key belongs to. Not signed
   in, or signed in to another account than the target namespace, ends the
   task before anything changes on the server;
3. /api/copy: unless the source already is the target name. The copy is a
   second manifest over the same blobs, so it costs no disk space, and
   deleting it later only removes blobs no other manifest uses;
4. /api/push, streamed: progress lines summed over layers until "success".

A push runs for hours, so it has no overall deadline. Instead it ends when no
new progress arrives for the idle timeout: nothing at all, or only repeats of
the last line (Ollama 0.40 repeats a layer's progress every 60 ms even while
its upload is stuck). The other calls use hard deadlines like the model
manager's (app/ollama_models.py, whose socket code this reuses).

Ollama's API has no way to cancel a push other than closing its connection.
The push runs under the request's context, which Go's HTTP server cancels
when the client goes away; blob uploads stop once nothing waits for them, and
the manifest is pushed only after all blobs, so a cancelled push never shows
up on ollama.com (read from Ollama 0.40.21's server/routes.go and
server/upload.go, not tested against a real server).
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
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from . import ollama_models
from .ollama_import import ollama_model_name_error
from .ollama_models import (
    CHUNK_SIZE_LINE,
    MAX_HEADER_BYTES,
    OllamaAnswerError,
    OllamaTarget,
    OllamaUnreachable,
    _Deadline,
    _error_text,
    _integer,
    _string,
    canonical_model_name,
    check_answer,
    exchange,
    request_json,
    validate_model_name,
)

DEFAULT_TIMEOUTS = {"idle": 600.0, "check": 15.0, "copy": 30.0}
TIMEOUT_VARIABLES = {
    "idle": "OLLAMA_PUSH_IDLE_TIMEOUT",
    "check": "OLLAMA_PUSH_CHECK_TIMEOUT",
    "copy": "OLLAMA_PUSH_COPY_TIMEOUT",
}
TIMEOUT_RANGES = {"idle": (10.0, 86_400.0), "check": (0.5, 600.0), "copy": (0.5, 600.0)}
# The key data/settings.json keeps the last namespace under, beside the UI settings.
NAMESPACE_SETTING = "ollama_push_namespace"
TARGET_LENGTH_LIMIT = 250
LOG_LINES = 200
# How often the push loop wakes up to look at cancel and the idle clock.
POLL_INTERVAL = 0.25
# The window the transfer rate is measured over.
RATE_WINDOW = 20.0
# A progress line is a few hundred bytes; anything longer is not Ollama.
MAX_LINE_BYTES = 1024 * 1024
MAX_ERROR_BODY = 64 * 1024
# Lines in a 200 stream that are not JSON before it counts as not Ollama.
MAX_GARBAGE_LINES = 20
WAIT_GRACE = 0.25
HUB = "https://ollama.com"
ACTIVE = ("preparing", "copying", "pushing", "cancelling")
FINISHED = ("completed", "failed", "cancelled")

# Ollama's own rules (types/model/name.go isValidPart): a namespace has no
# dots, a model or tag may; every part starts with a letter, digit or "_".
NAMESPACE_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*")
PART_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")

# How Ollama 0.40 words a refused push: "unauthorized: access denied" after two
# 401s, "401: <body>" when ollama.com refuses the key, "http status 401
# Unauthorized: ..." from a part upload. `ollama push` itself tests for the
# first two words.
AUTH_ERROR = re.compile(r"unauthori[sz]ed|access denied|forbidden|^\s*40[13]\b|http status 40[13]")
INVALID_NAME_ERROR = re.compile(r"invalid.*\b(name|destination|source|model)\b|\b(name|destination|source)\b.*invalid")
NOT_FOUND_ERROR = re.compile(r"not found|no such file|file does not exist|couldn't retrieve manifest")
HUB_ERROR = re.compile(
    r"dial tcp|no such host|lookup |connection refused|connection reset|broken pipe|i/o timeout"
    r"|timeout|deadline exceeded|tls|x509|certificate|network is unreachable|no route to host"
    r"|temporary failure|max retries exceeded|unexpected eof|\beof\b|bad gateway|service unavailable"
    r"|gateway timeout|\b50[234]\b"
)


def timeouts_from_env(environ=None) -> dict[str, float]:
    """The idle timeout and the hard deadlines, in seconds, from the environment."""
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


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class HubName:
    namespace: str
    model: str
    tag: str

    @property
    def full(self) -> str:
        return f"{self.namespace}/{self.model}:{self.tag}"

    @property
    def short(self) -> str:
        """As `ollama push` prints it: ":latest" left out."""
        return self.full.removesuffix(":latest")

    @property
    def hub_url(self) -> str:
        return f"{HUB}/{self.short}"

    @property
    def pull_command(self) -> str:
        return f"ollama pull {self.short}"


def parse_hub_name(value) -> HubName:
    """A target on ollama.com, `namespace/model[:tag]`; ValueError in zh-TW if not."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("請輸入 ollama.com 上的目標名稱（namespace/模型名[:tag]）")
    name = value.strip()
    if len(name) > TARGET_LENGTH_LIMIT:
        raise ValueError(f"目標名稱不可超過 {TARGET_LENGTH_LIMIT} 字元")
    if any(character.isspace() or ord(character) < 0x20 or ord(character) == 0x7F for character in name):
        raise ValueError("目標名稱不可包含空白或控制字元")
    error = ollama_model_name_error(name)
    if error:
        raise ValueError(error)
    body, colon, tag = name.partition(":")
    if colon and not tag:
        # ollama_model_name_error skips an empty tag; "model:" is not "model:latest".
        raise ValueError("Ollama 名稱不可包含空白的段（連續的 / 或 :）")
    parts = body.split("/")
    if len(parts) == 1:
        raise ValueError(
            "目標名稱必須是 namespace/模型名 或 namespace/模型名:tag，"
            "namespace 是你的 ollama.com 帳號名稱（例如 your-name/my-model）"
        )
    if len(parts) > 2:
        raise ValueError("只能推送到 ollama.com：目標名稱不可包含 registry 主機，請寫成 namespace/模型名[:tag]")
    namespace, model = parts
    tag = tag or "latest"
    if not NAMESPACE_PATTERN.fullmatch(namespace):
        raise ValueError(
            f"namespace「{namespace}」只能包含英文字母、數字、_ 與 -，並以字母、數字或 _ 開頭（不可有 .）"
        )
    if namespace.casefold() == "library":
        raise ValueError("library 是 Ollama 官方模型的 namespace，不能推送；請用你的 ollama.com 帳號名稱")
    for label, part in (("模型名", model), ("tag", tag)):
        if not PART_PATTERN.fullmatch(part):
            raise ValueError(f"{label}「{part}」只能包含英文字母、數字、_、- 與 .，並以字母、數字或 _ 開頭")
    return HubName(namespace, model, tag)


def valid_namespace(value) -> str | None:
    if isinstance(value, str) and len(value) <= 80 and NAMESPACE_PATTERN.fullmatch(value):
        return value
    return None


def signin_message(signin_url: str | None, raw: str | None) -> str:
    """What to do when the Ollama server is not signed in (Ollama 0.40)."""
    lines = [
        "Ollama 伺服器沒有登入 ollama.com 帳號（或它的公鑰不在帳號裡），ollama.com 不接受它推送。"
        "Ollama 0.40 的做法：",
        "1. 在執行 Ollama 的機器上執行 ollama signin；Ollama 在 Docker 裡就執行 "
        "docker exec -it <Ollama 容器名稱> ollama signin。容器裡沒有瀏覽器，指令會印出一個 "
        "https://ollama.com/connect?... 網址。",
        "2. 用已登入你 ollama.com 帳號（目標 namespace 那個帳號）的瀏覽器開啟該網址，確認把這台 Ollama 連到帳號。"
        + (f"也可以直接開啟這個網址（就是 ollama signin 會印出的那個）：{signin_url}" if signin_url else ""),
        "3. 另一種做法：把 Ollama 的公鑰貼到 https://ollama.com/settings/keys 的「Add Ollama Public Key」；"
        "Docker 裡的公鑰通常可用 docker exec <Ollama 容器名稱> cat /root/.ollama/id_ed25519.pub 取得。",
        "4. 完成後再按一次推送，不必重新啟動 Ollama。",
    ]
    if raw:
        lines.append(f"Ollama 的原始訊息：{raw}")
    return "\n".join(lines)


def mismatch_message(user: str, namespace: str, raw: str | None = None) -> str:
    text = (
        f"Ollama 伺服器登入的 ollama.com 帳號是「{user}」，不能推送到「{namespace}」名下。"
        f"請把目標名稱的 namespace 改成「{user}」，或讓 Ollama 改登入「{namespace}」的帳號"
        "（ollama signout 後再 ollama signin）。"
    )
    if raw:
        text += f"\nOllama 的原始訊息：{raw}"
    return text


class PushRefused(Exception):
    """The request cannot be carried out; the endpoint answers status_code."""

    def __init__(self, status_code: int, status: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.status = status
        self.message = message


class _Failure(Exception):
    def __init__(self, kind: str, message: str, raw: str | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.raw = raw or None


class _Cancelled(Exception):
    pass


class OllamaPushRequest(BaseModel):
    source: str = Field(min_length=1, max_length=500)
    target: str = Field(min_length=1, max_length=TARGET_LENGTH_LIMIT)
    base_url: str | None = Field(default=None, max_length=500)
    replace_existing: bool = False
    ignore_namespace_mismatch: bool = False


@dataclass
class PushTask:
    id: str
    status: str
    source: str
    target: str
    namespace: str
    base_url: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    replace_existing: bool = False
    ignore_namespace_mismatch: bool = False
    copy_needed: bool = False
    copied: bool = False
    replaced_existing: bool = False
    status_line: str | None = None
    bytes_completed: int = 0
    bytes_total: int = 0
    model_size: int | None = None
    layers_seen: int = 0
    layers_done: int = 0
    idle_timeout: float = DEFAULT_TIMEOUTS["idle"]
    signed_in_as: str | None = None
    signin_url: str | None = None
    error_kind: str | None = None
    error: str | None = None
    raw_error: str | None = None
    hub_url: str | None = None
    pull_command: str | None = None
    copy_removed: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Layer:
    total: int = 0
    completed: int = 0
    done: bool = False


class _Run:
    """A push and what only its worker needs: layers, log, cancel, socket."""

    def __init__(self, task: PushTask, name: HubName) -> None:
        self.task = task
        self.name = name
        self.layers: dict[str, _Layer] = {}
        self.log: deque[str] = deque(maxlen=LOG_LINES)
        self.samples: deque[tuple[float, int]] = deque()
        self.cancel = threading.Event()
        self.socket: socket.socket | None = None
        self.deadline: _Deadline | None = None
        self.last_change = time.monotonic()
        self.logged_percent = -1
        # The push request went out: from then on cancel closes its connection.
        self.streaming = False
        self.succeeded = False
        self.garbage = 0


def _shutdown(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        # As in ollama_models: the descriptor, not the TLS layer the worker reads.
        socket.socket.shutdown(sock, socket.SHUT_RDWR)
    except OSError:
        pass


def _human(size: int | None) -> str:
    value = float(size or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1000:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} TB"


def _short_digest(digest: str) -> str:
    return digest[7:19] if digest.startswith("sha256:") and len(digest) > 19 else digest.removeprefix("sha256:")


class _StreamReader:
    """An HTTP/1.x response read as it arrives, handing out complete body lines
    and keeping nothing it has handed out (a push streams for hours)."""

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.status: int | None = None
        self.headers: dict[str, str] = {}
        self.framing = "eof"
        self.remaining = 0
        self.complete = False
        self._state = "size"
        self._chunk_left = 0
        self._line = bytearray()

    def feed(self, data: bytes) -> list[bytes]:
        self.buffer += data
        if self.status is None:
            end = self.buffer.find(b"\r\n\r\n")
            if end < 0:
                if len(self.buffer) > MAX_HEADER_BYTES:
                    raise OllamaAnswerError("回應的標頭過長，不是 Ollama 的回應")
                return []
            self._parse_head(bytes(self.buffer[:end]))
            del self.buffer[:end + 4]
        return self._lines(self._body())

    def finish(self) -> list[bytes]:
        """The server closed the connection: the last line, if any."""
        if self.status is None:
            if not self.buffer:
                raise OllamaUnreachable("closed", "連線建立後，伺服器沒有回應就關閉了連線", phase="receive")
            raise OllamaUnreachable("network", "回應標頭還沒傳完，連線就被關閉了", phase="receive")
        if self.framing == "eof":
            self.complete = True
        return self.rest()

    def rest(self) -> list[bytes]:
        """A last line without a newline (a plain JSON error reply has none)."""
        rest, self._line = bytes(self._line), bytearray()
        return [rest] if rest.strip() else []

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
            self.framing, self.remaining, self.complete = "length", 0, True
        elif "chunked" in self.headers.get("transfer-encoding", "").lower():
            self.framing = "chunked"
        elif "content-length" in self.headers:
            value = self.headers["content-length"]
            if not value.isdigit():
                raise OllamaAnswerError("回應的 Content-Length 無效", self.status)
            self.framing, self.remaining = "length", int(value)
            self.complete = self.remaining == 0

    def _body(self) -> bytes:
        if self.framing == "eof":
            body, self.buffer = bytes(self.buffer), bytearray()
            return body
        if self.framing == "length":
            take = min(self.remaining, len(self.buffer))
            body = bytes(self.buffer[:take])
            del self.buffer[:take]
            self.remaining -= take
            self.complete = self.remaining == 0
            return body
        body = bytearray()
        while not self.complete:
            if self._state == "size":
                end = self.buffer.find(b"\r\n")
                if end < 0:
                    if len(self.buffer) > 1024:
                        raise OllamaAnswerError("回應的 chunked 編碼錯誤", self.status)
                    break
                size_text = bytes(self.buffer[:end]).split(b";", 1)[0].strip()
                if not CHUNK_SIZE_LINE.fullmatch(size_text):
                    raise OllamaAnswerError("回應的 chunked 編碼錯誤", self.status)
                del self.buffer[:end + 2]
                self._chunk_left = int(size_text, 16)
                if self._chunk_left == 0:
                    self.complete = True
                    break
                self._state = "data"
            elif self._state == "data":
                if not self.buffer:
                    break
                take = min(self._chunk_left, len(self.buffer))
                body += self.buffer[:take]
                del self.buffer[:take]
                self._chunk_left -= take
                if self._chunk_left == 0:
                    self._state = "end"
            else:
                if len(self.buffer) < 2:
                    break
                if self.buffer[:2] != b"\r\n":
                    raise OllamaAnswerError("回應的 chunked 編碼錯誤", self.status)
                del self.buffer[:2]
                self._state = "size"
        return bytes(body)

    def _lines(self, body: bytes) -> list[bytes]:
        if not body:
            return []
        self._line += body
        *lines, rest = self._line.split(b"\n")
        if len(rest) > MAX_LINE_BYTES:
            raise OllamaAnswerError("回應中有過長的一行，不是 Ollama 的推送進度", self.status)
        self._line = bytearray(rest)
        return [bytes(line) for line in lines if line.strip()]


def whoami(target: OllamaTarget, deadline: _Deadline) -> dict:
    """Which ollama.com account the server's key belongs to (POST /api/me).

    Raises OllamaUnreachable when nothing usable came back.
    """
    deadline.step = "me"
    status, body = exchange(target, "POST", "/api/me", None, deadline, MAX_ERROR_BODY)
    raw = _error_text(body)
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        data = None
    data = data if isinstance(data, dict) else {}
    user = _string(data.get("name"), 80)
    if 200 <= status < 300 and user:
        return {"status": "signed_in", "user": user, "plan": _string(data.get("plan"), 40)}
    if status == 401:
        url = data.get("signin_url")
        # Shown as a link: only ever one to ollama.com.
        url = url[:2000] if isinstance(url, str) and url.startswith(f"{HUB}/") else None
        return {"status": "not_signed_in", "signin_url": url, "raw": raw}
    return {"status": "unknown", "http_status": status, "raw": raw}


def account_detail(result: dict) -> str:
    status = result["status"]
    if status == "signed_in":
        return f"Ollama 已登入 ollama.com 帳號「{result['user']}」"
    if status == "not_signed_in":
        return signin_message(result.get("signin_url"), result.get("raw"))
    code = result.get("http_status")
    raw = result.get("raw") or ""
    if code == 404:
        return "這個 Ollama 版本沒有 /api/me，無法事先確認登入狀態（推送時才會知道）"
    if code == 503:
        return f"Ollama 目前無法向 ollama.com 確認帳號（{raw or 'account unavailable'}），可能是 Ollama 所在的機器連不上 ollama.com"
    return f"無法確認 Ollama 的 ollama.com 登入狀態（HTTP {code}{'：' + raw if raw else ''}）"


async def _bounded(work: Callable[[_Deadline], object], deadline: _Deadline):
    """Run work in a thread of its own and stop waiting at its deadline.

    Only name resolution can outlast the deadline (see ollama_models); the
    thread is then left to end on its own.
    """
    future: concurrent.futures.Future = concurrent.futures.Future()

    def run() -> None:
        try:
            future.set_result(work(deadline))
        except BaseException as exc:  # noqa: BLE001 - handed to the waiting endpoint
            future.set_exception(exc)

    threading.Thread(target=run, name="ollama-push-call", daemon=True).start()
    try:
        return await asyncio.wait_for(
            asyncio.shield(asyncio.wrap_future(future)), timeout=deadline.seconds + WAIT_GRACE
        )
    except TimeoutError:
        if future.done():
            return future.result()
        deadline.abort()
        raise deadline.timeout() from None


class OllamaPushService:
    """One push at a time from an Ollama server to ollama.com."""

    def __init__(
        self,
        default_base_url: str,
        timeouts: dict[str, float] | None = None,
        in_use: Callable[[], dict[str, str]] | None = None,
        load_namespace: Callable[[], object] | None = None,
        save_namespace: Callable[[str], None] | None = None,
        poll_interval: float = POLL_INTERVAL,
    ) -> None:
        self.default_base_url = default_base_url
        self.timeouts = {**DEFAULT_TIMEOUTS, **(timeouts or timeouts_from_env())}
        self._in_use = in_use or dict
        self._load_namespace = load_namespace or (lambda: None)
        self._save_namespace = save_namespace or (lambda value: None)
        self.poll_interval = poll_interval
        self._lock = threading.Lock()
        self._run: _Run | None = None
        self._removing = False

    def target(self, base_url: str | None) -> OllamaTarget:
        """The caller's address, or the server default; ValueError if invalid."""
        return OllamaTarget(base_url if (base_url or "").strip() else self.default_base_url)

    # --- what the page reads ------------------------------------------------

    def stored_namespace(self) -> str | None:
        try:
            return valid_namespace(self._load_namespace())
        except Exception:  # noqa: BLE001 - a prefill, never worth an error
            return None

    def status(self) -> dict:
        return {
            "task": self.snapshot(),
            "namespace": self.stored_namespace(),
            "idle_timeout": self.timeouts["idle"],
            "default_base_url": self.default_base_url,
        }

    def snapshot(self) -> dict | None:
        with self._lock:
            run = self._run
            return None if run is None else self._snapshot(run)

    def _snapshot(self, run: _Run) -> dict:
        task = run.task
        result = asdict(task)
        result["warnings"] = list(task.warnings)
        result["active"] = task.status in ACTIVE
        if task.status == "completed":
            result["percent"] = 100.0
        elif task.bytes_total > 0:
            result["percent"] = round(min(100.0, 100.0 * task.bytes_completed / task.bytes_total), 1)
        else:
            result["percent"] = None
        result["rate_bytes_per_s"] = self._rate(run) if task.status == "pushing" else None
        result["copy_removable"] = task.status in FINISHED and task.copied and not task.copy_removed
        result["log"] = list(run.log)
        return result

    @staticmethod
    def _rate(run: _Run) -> float | None:
        if len(run.samples) < 2:
            return None
        (first_time, first_bytes), (last_time, last_bytes) = run.samples[0], run.samples[-1]
        if last_time - first_time < 1.0:
            return None
        return round(max(0.0, (last_bytes - first_bytes) / (last_time - first_time)), 1)

    def in_use(self) -> dict[str, str]:
        """The source and target of the active push, for the delete guard.

        Read without the lock: this runs on the event loop, and a task's
        status is replaced, never changed in place.
        """
        run = self._run
        if run is None or run.task.status not in ACTIVE:
            return {}
        task = run.task
        return {name: f"正在推送到 ollama.com（{task.source} → {task.target}）" for name in (task.source, task.target)}

    # --- starting and stopping ----------------------------------------------

    def _names_in_use(self) -> dict[str, str]:
        """What other WebUI tasks use. The callback may list this service's own
        entries too (main.py's ollama_models_in_use does); those are left out."""
        own = set(self.in_use().items())
        return {
            canonical_model_name(name): reason
            for name, reason in (self._in_use() or {}).items()
            if isinstance(name, str) and name.strip() and (name, reason) not in own
        }

    def start(
        self,
        source: str,
        target: str,
        base_url: str | None = None,
        replace_existing: bool = False,
        ignore_namespace_mismatch: bool = False,
    ) -> dict:
        """Start a push; ValueError for bad input, PushRefused when it cannot run now."""
        address = self.target(base_url)
        source = validate_model_name(source)
        name = parse_hub_name(target)
        in_use = self._names_in_use()
        for candidate in (source, name.full):
            reason = in_use.get(canonical_model_name(candidate))
            if reason:
                raise PushRefused(409, "in_use", f"{candidate} 正被其他工作使用：{reason}")
        with self._lock:
            current = self._run
            if current is not None and current.task.status in ACTIVE:
                raise PushRefused(
                    409, "busy",
                    f"已有推送進行中（{current.task.source} → {current.task.target}），請等它結束或先取消",
                )
            task = PushTask(
                id=uuid.uuid4().hex,
                status="preparing",
                source=source,
                target=name.full,
                namespace=name.namespace,
                base_url=address.url,
                created_at=utc_now(),
                replace_existing=replace_existing,
                ignore_namespace_mismatch=ignore_namespace_mismatch,
                copy_needed=canonical_model_name(source) != canonical_model_name(name.full),
                idle_timeout=self.timeouts["idle"],
            )
            run = _Run(task, name)
            self._run = run
            self._log(run, f"推送 {source} → ollama.com/{name.short}（Ollama：{address.url}）")
        try:
            self._save_namespace(name.namespace)
        except Exception as exc:  # noqa: BLE001 - the prefill is a convenience
            with self._lock:
                task.warnings.append(f"無法記住 namespace：{exc}")
        threading.Thread(target=self._work, args=(run,), name="ollama-push", daemon=True).start()
        return self.snapshot()

    def cancel(self) -> dict:
        with self._lock:
            run = self._run
            if run is None or run.task.status not in ACTIVE:
                raise PushRefused(409, "not_active", "目前沒有進行中的推送")
            if run.task.status != "cancelling":
                run.task.status = "cancelling"
                self._log(run, "取消推送")
            run.cancel.set()
            sock = run.socket
            deadline = run.deadline
        # The copy is let finish (a second within its deadline), so whether it
        # happened is known; the read-only checks and the push are cut off.
        _shutdown(sock)
        if deadline is not None:
            deadline.abort()
        return self.snapshot()

    # --- the worker -------------------------------------------------------------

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
            push_name = self._prepare(run, target)
            if task.copy_needed and push_name is None:
                self._copy(run, target)
                push_name = task.target
            self._push(run, target, push_name)
        except _Cancelled:
            self._finish(run, "cancelled")
        except _Failure as failure:
            if run.cancel.is_set():
                self._finish(run, "cancelled")
            else:
                self._finish(run, "failed", failure)
        except Exception as exc:  # noqa: BLE001 - a task must always end
            self._finish(run, "failed", _Failure("ollama_error", f"推送時發生未預期的錯誤：{exc}", str(exc)))
        else:
            self._finish(run, "completed")

    def _finish(self, run: _Run, status: str, failure: _Failure | None = None) -> None:
        with self._lock:
            task = run.task
            run.socket = None
            run.deadline = None
            task.finished_at = utc_now()
            if failure is not None:
                task.error_kind, task.error, task.raw_error = failure.kind, failure.message, failure.raw
                self._log(run, f"失敗：{failure.message.splitlines()[0]}")
            elif status == "completed":
                task.hub_url = run.name.hub_url
                task.pull_command = run.name.pull_command
                self._log(run, f"推送完成：{task.hub_url}")
            elif status == "cancelled":
                if not run.streaming:
                    self._log(run, "已在推送開始前取消")
                else:
                    self._log(
                        run,
                        "已關閉與 Ollama 的推送連線；Ollama 會隨之停止上傳，ollama.com 上不會出現不完整的模型"
                        "（已上傳完成的層下次推送會略過）",
                    )
            if task.copied and status in FINISHED and not task.copy_removed:
                self._log(run, f"Ollama 上保留了複本 {task.target}（不另佔磁碟空間），可在這裡移除")
            task.status = status

    def _checked(self, run: _Run, seconds: float) -> _Deadline:
        """A deadline for a read-only call, which cancel cuts off."""
        deadline = _Deadline(seconds)
        with self._lock:
            if run.cancel.is_set():
                raise _Cancelled
            run.deadline = deadline
        return deadline

    def _prepare(self, run: _Run, target: OllamaTarget) -> str | None:
        """Check the names and the account. Returns the name to push when no
        copy is needed, else None."""
        task = run.task
        with self._lock:
            self._log(run, "取得 Ollama 的模型清單")
        try:
            data = request_json(target, "GET", "/api/tags", None, self._checked(run, self.timeouts["check"]))
        except OllamaUnreachable as exc:
            if run.cancel.is_set():
                raise _Cancelled from None
            raise _Failure("ollama_unreachable", f"找不到 Ollama：{exc.message}", exc.error) from None
        except OllamaAnswerError as exc:
            raise _Failure("ollama_error", f"Ollama 在取得模型清單時回應錯誤：{exc.message}", exc.error) from None
        tags = data.get("models")
        entries = [item for item in tags if isinstance(item, dict)] if isinstance(tags, list) else []
        source_entry = next((item for item in entries if task.source in (item.get("name"), item.get("model"))), None)
        if source_entry is None:
            raise _Failure("not_found", f"Ollama 上沒有名稱完全相符的模型：{task.source}（請重新整理模型清單）")
        target_key = canonical_model_name(task.target)
        target_entry = next(
            (item for item in entries
             if any(isinstance(value, str) and canonical_model_name(value) == target_key
                    for value in (item.get("name"), item.get("model")))),
            None,
        )
        with self._lock:
            task.model_size = _integer(source_entry.get("size"))
            task.bytes_total = max(task.bytes_total, task.model_size or 0)
        push_name: str | None = None
        if not task.copy_needed:
            push_name = task.source
        elif target_entry is not None:
            listed = _string(target_entry.get("name") or target_entry.get("model"), None) or task.target
            same = source_entry.get("digest") and source_entry.get("digest") == target_entry.get("digest")
            if same:
                push_name = listed
                with self._lock:
                    self._log(run, f"Ollama 上已有 {listed}，與 {task.source} 是同一個模型，略過複製")
            elif not task.replace_existing:
                raise _Failure(
                    "target_exists",
                    f"Ollama 上已經有名為 {listed} 的另一個模型（與 {task.source} 不同）。"
                    f"要讓 {task.source} 取代這個名稱，請選擇覆蓋後再推送；或改用其他目標名稱。",
                )
            else:
                with self._lock:
                    task.replaced_existing = True
        # Checked again: a task may have started since the request came in.
        in_use = self._names_in_use()
        for candidate in (task.source, task.target):
            reason = in_use.get(canonical_model_name(candidate))
            if reason:
                raise _Failure("in_use", f"{candidate} 正被其他工作使用：{reason}")
        self._check_account(run, target)
        return push_name

    def _check_account(self, run: _Run, target: OllamaTarget) -> None:
        task = run.task
        with self._lock:
            self._log(run, "向 Ollama 確認 ollama.com 登入狀態")
        try:
            account = whoami(target, self._checked(run, self.timeouts["check"]))
        except (OllamaUnreachable, OllamaAnswerError) as exc:
            if run.cancel.is_set():
                raise _Cancelled from None
            account = {"status": "unknown", "http_status": getattr(exc, "http_status", None), "raw": exc.message}
        if account["status"] == "not_signed_in":
            with self._lock:
                task.signin_url = account.get("signin_url")
            raise _Failure("not_signed_in", signin_message(account.get("signin_url"), account.get("raw")),
                           account.get("raw"))
        if account["status"] == "signed_in":
            user = account["user"]
            with self._lock:
                task.signed_in_as = user
                self._log(run, f"Ollama 已登入 ollama.com 帳號 {user}")
            if user.casefold() != task.namespace.casefold():
                if not task.ignore_namespace_mismatch:
                    raise _Failure("namespace_mismatch", mismatch_message(user, task.namespace))
                with self._lock:
                    task.warnings.append(f"Ollama 登入的帳號是「{user}」，與 namespace「{task.namespace}」不同，仍照要求推送")
            return
        with self._lock:
            warning = account_detail(account) + "；仍會嘗試推送"
            task.warnings.append(warning)
            self._log(run, warning)

    def _copy(self, run: _Run, target: OllamaTarget) -> None:
        task = run.task
        self._set_status(run, "copying")
        with self._lock:
            run.deadline = None  # the copy is let finish; see cancel()
            self._log(run, f"在 Ollama 上複製 {task.source} → {task.target}")
        deadline = _Deadline(self.timeouts["copy"])
        deadline.step = "copy"
        try:
            status, body = exchange(
                target, "POST", "/api/copy", {"source": task.source, "destination": task.target},
                deadline, MAX_ERROR_BODY,
            )
        except OllamaUnreachable as exc:
            if deadline.phase in ("send", "receive"):
                raise _Failure(
                    "ollama_unreachable",
                    f"已送出複製要求，但沒有收到 Ollama 的確認（{exc.message}）；請重新整理模型清單看 {task.target} 是否已建立",
                    exc.error,
                ) from None
            raise _Failure("ollama_unreachable", f"找不到 Ollama：{exc.message}", exc.error) from None
        except OllamaAnswerError as exc:
            raise _Failure("copy_failed", f"Ollama 複製模型時的回應無法辨識：{exc.message}", exc.error) from None
        raw = _error_text(body)
        if status == 404:
            raise _Failure("not_found", f"Ollama 找不到來源模型 {task.source}", raw)
        if not 200 <= status < 300:
            if status == 400 and INVALID_NAME_ERROR.search(raw.lower()):
                raise _Failure("invalid_name", f"Ollama 不接受這個名稱：{raw}", raw)
            raise _Failure("copy_failed", f"Ollama 複製模型失敗（HTTP {status}）{'：' + raw if raw else ''}", raw)
        with self._lock:
            task.copied = True
            if raw and raw.lower() != "success":
                self._log(run, f"Ollama 複製時的提醒：{raw}")
            self._log(run, f"已建立 {task.target}" + ("（取代了原本同名的模型）" if task.replaced_existing else ""))

    def _open(self, run: _Run, target: OllamaTarget, name: str) -> socket.socket:
        """Connect and send the push request within the check deadline."""
        deadline = self._checked(run, self.timeouts["check"])
        deadline.step = "push"
        deadline.phase = "resolve"
        try:
            addresses = ollama_models._resolve(target.host, target.port)
        except (OSError, UnicodeError) as exc:
            raise OllamaUnreachable("dns", f"無法解析主機名稱 {target.host}", str(exc), "resolve") from None
        deadline.remaining()
        deadline.phase = "connect"
        sock = ollama_models._connect(addresses, deadline)
        try:
            if target.scheme == "https":
                deadline.phase = "tls"
                sock.settimeout(deadline.remaining())
                sock = ssl.create_default_context().wrap_socket(sock, server_hostname=target.host)
                deadline.attach(sock)
            deadline.phase = "send"
            body = json.dumps({"model": name, "stream": True}).encode("utf-8")
            head = [
                f"POST {target.prefix}/api/push HTTP/1.1",
                f"Host: {target.host_header}",
                "User-Agent: heretic-webui",
                "Accept: application/x-ndjson",
                "Connection: close",
                "Content-Type: application/json",
                f"Content-Length: {len(body)}",
            ]
            sock.settimeout(deadline.remaining())
            sock.sendall(("\r\n".join(head) + "\r\n\r\n").encode("ascii") + body)
        except BaseException:
            deadline.detach(sock)
            sock.close()
            raise
        deadline.detach(sock)
        with self._lock:
            run.deadline = None
            run.socket = sock
            run.streaming = True
            cancelled = run.cancel.is_set()
        if cancelled:
            sock.close()
            raise _Cancelled
        return sock

    def _push(self, run: _Run, target: OllamaTarget, name: str) -> None:
        task = run.task
        self._set_status(run, "pushing")
        with self._lock:
            self._log(run, f"開始推送 {name}")
        try:
            sock = self._open(run, target, name)
        except OllamaUnreachable as exc:
            if run.cancel.is_set():
                raise _Cancelled from None
            raise _Failure("ollama_unreachable", f"無法連到 Ollama 開始推送：{exc.message}", exc.error) from None
        except (TimeoutError, ssl.SSLError, OSError) as exc:
            if run.cancel.is_set():
                raise _Cancelled from None
            raise _Failure("ollama_unreachable", f"無法連到 Ollama 開始推送：{exc}", str(exc)) from None
        reader = _StreamReader()
        idle = self.timeouts["idle"]
        with self._lock:
            run.last_change = time.monotonic()
        try:
            while not reader.complete:
                if run.cancel.is_set():
                    raise _Cancelled
                left = run.last_change + idle - time.monotonic()
                if left <= 0:
                    raise _Failure(
                        "idle_timeout",
                        f"Ollama 已經 {idle:g} 秒沒有新的推送進度（停在：{task.status_line or '尚未開始'}），"
                        "已關閉連線中止推送。可能是 Ollama 連不上 ollama.com 或上傳卡住；"
                        "已上傳完成的層下次推送會略過。",
                    )
                try:
                    sock.settimeout(max(0.01, min(self.poll_interval, left)))
                    chunk = sock.recv(65536)
                except TimeoutError:
                    continue
                except (OSError, ssl.SSLError) as exc:
                    if run.cancel.is_set():
                        raise _Cancelled from None
                    if run.succeeded:
                        break  # "success" came; only the end of the stream was lost
                    raise self._disconnected(str(exc)) from None
                if run.cancel.is_set():
                    raise _Cancelled
                if not chunk:
                    for line in reader.finish():
                        self._handle_line(run, reader, line, target)
                    break
                lines = reader.feed(chunk)
                if reader.complete:
                    lines += reader.rest()
                for line in lines:
                    self._handle_line(run, reader, line, target)
        except OllamaUnreachable as exc:
            raise self._disconnected(exc.message) from None
        except OllamaAnswerError as exc:
            raise _Failure("ollama_error", f"Ollama 的推送回應無法辨識：{exc.message}", exc.error) from None
        finally:
            with self._lock:
                run.socket = None
            sock.close()
        if reader.status is not None and reader.status >= 400:
            raise _Failure("ollama_error", f"Ollama 回應 HTTP {reader.status}，推送沒有開始")
        if not run.succeeded:
            raise self._disconnected(None)

    @staticmethod
    def _disconnected(error: str | None) -> _Failure:
        return _Failure(
            "disconnected",
            "Ollama 在推送途中中斷了連線（伺服器可能重新啟動或當機），推送沒有完成。"
            "ollama.com 上不會出現不完整的模型；重新推送時，已上傳完成的層會略過。",
            error,
        )

    def _handle_line(self, run: _Run, reader: _StreamReader, line: bytes, target: OllamaTarget) -> None:
        try:
            data = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            data = None
        if not isinstance(data, dict):
            text = line[:300].decode("utf-8", "replace").strip()
            if reader.status is not None and reader.status >= 400:
                raise _Failure("ollama_error", f"Ollama 回應 HTTP {reader.status}：{text}", text)
            run.garbage += 1
            if run.garbage > MAX_GARBAGE_LINES:
                raise _Failure("ollama_error", "推送的回應不是 Ollama 的進度格式，這個位址上可能不是 Ollama", text)
            with self._lock:
                self._log(run, f"無法解析的回應：{text}")
            return
        error = data.get("error")
        if error:
            raise self._classify(run, str(error)[:2000], target, reader.status)
        if reader.status is not None and reader.status >= 400:
            raise _Failure("ollama_error", f"Ollama 回應 HTTP {reader.status}", json.dumps(data)[:300])
        status = _string(data.get("status"), 200) or ""
        digest = _string(data.get("digest"), 100)
        total = _integer(data.get("total"))
        completed = _integer(data.get("completed"))
        now = time.monotonic()
        with self._lock:
            task = run.task
            changed = False
            if status and status != task.status_line:
                task.status_line = status
                changed = True
                if not digest:
                    self._log(run, f"Ollama：{status}")
            if digest:
                changed = self._update_layer(run, digest, total, completed) or changed
            if status == "success":
                run.succeeded = True
                changed = True
            if changed:
                run.last_change = now

    def _update_layer(self, run: _Run, digest: str, total: int | None, completed: int | None) -> bool:
        """Called with the lock held; whether anything changed."""
        task = run.task
        layer = run.layers.get(digest)
        changed = False
        new = layer is None
        if new:
            layer = run.layers[digest] = _Layer()
            changed = True
        if total is not None and total >= 0 and total != layer.total:
            layer.total = total
            changed = True
        if completed is not None and completed >= 0 and completed != layer.completed:
            layer.completed = completed
            changed = True
        label = "模型（合併的 tensor 層）" if digest == "sha256:model" else f"層 {_short_digest(digest)}"
        finished = layer.total > 0 and layer.completed >= layer.total
        if new:
            if finished:
                self._log(run, f"{label} 已在 ollama.com 上，略過（{_human(layer.total)}）")
            else:
                self._log(run, f"上傳{label}（{_human(layer.total)}）")
        if finished and not layer.done:
            layer.done = True
            if not new:
                self._log(run, f"{label} 上傳完成")
        if not changed:
            return False
        seen_total = sum(item.total for item in run.layers.values())
        task.bytes_completed = sum(
            min(item.completed, item.total) if item.total else item.completed for item in run.layers.values()
        )
        task.bytes_total = max(seen_total, task.model_size or 0, task.bytes_completed)
        task.layers_seen = len(run.layers)
        task.layers_done = sum(item.done for item in run.layers.values())
        now = time.monotonic()
        run.samples.append((now, task.bytes_completed))
        while len(run.samples) > 2 and now - run.samples[0][0] > RATE_WINDOW:
            run.samples.popleft()
        if task.bytes_total > 0:
            percent = int(100 * task.bytes_completed / task.bytes_total)
            if percent // 5 > run.logged_percent // 5 and 0 < percent < 100:
                run.logged_percent = percent
                self._log(run, f"進度 {percent}%（{_human(task.bytes_completed)} / {_human(task.bytes_total)}）")
        return True

    def _classify(self, run: _Run, raw: str, target: OllamaTarget, http_status: int | None) -> _Failure:
        task = run.task
        text = raw.lower()
        if AUTH_ERROR.search(text):
            try:
                account = whoami(target, self._checked(run, self.timeouts["check"]))
            except (OllamaUnreachable, OllamaAnswerError, _Cancelled):
                account = {"status": "unknown"}
            if account["status"] == "not_signed_in":
                with self._lock:
                    task.signin_url = account.get("signin_url")
                return _Failure("not_signed_in", signin_message(account.get("signin_url"), raw), raw)
            if account["status"] == "signed_in":
                user = account["user"]
                with self._lock:
                    task.signed_in_as = user
                if user.casefold() != task.namespace.casefold():
                    return _Failure("namespace_mismatch", mismatch_message(user, task.namespace, raw), raw)
                return _Failure(
                    "unauthorized",
                    f"ollama.com 拒絕了推送（未授權）。Ollama 已登入「{user}」，與 namespace 相同；"
                    f"請到 https://ollama.com/settings/keys 確認這台 Ollama 的公鑰仍在帳號裡，或重新執行 ollama signin。"
                    f"\nOllama 的原始訊息：{raw}",
                    raw,
                )
            return _Failure(
                "unauthorized",
                "ollama.com 拒絕了推送（未授權）。請確認目標的 namespace 是你的 ollama.com 帳號名稱，"
                "而且 Ollama 伺服器已登入這個帳號：\n" + signin_message(task.signin_url, raw),
                raw,
            )
        if INVALID_NAME_ERROR.search(text):
            return _Failure("invalid_name", f"Ollama 不接受這個名稱：{raw}", raw)
        if NOT_FOUND_ERROR.search(text):
            return _Failure("not_found", f"Ollama 找不到要推送的模型或它的檔案：{raw}", raw)
        if HUB_ERROR.search(text):
            return _Failure(
                "hub_unreachable",
                "Ollama 伺服器連不上 ollama.com，或上傳途中斷線。請確認 Ollama 所在的機器能連上 ollama.com；"
                f"已上傳完成的層下次推送會略過。\nOllama 的原始訊息：{raw}",
                raw,
            )
        prefix = f"Ollama 推送失敗（HTTP {http_status}）" if http_status and http_status >= 400 else "Ollama 推送失敗"
        return _Failure("ollama_error", f"{prefix}：{raw}", raw)

    # --- the copy afterwards -------------------------------------------------------

    async def account(self, base_url: str | None) -> dict:
        target = self.target(base_url)
        started = time.monotonic()
        deadline = _Deadline(self.timeouts["check"])
        try:
            result = await _bounded(lambda limit: whoami(target, limit), deadline)
            result["detail"] = account_detail(result)
        except OllamaUnreachable as exc:
            result = {"status": "unreachable", "reason": exc.reason, "phase": exc.phase,
                      "message": exc.message, "error": exc.error, "detail": f"找不到 Ollama：{exc.message}"}
        except OllamaAnswerError as exc:
            result = {"status": "unknown", "http_status": exc.http_status, "raw": exc.error,
                      "detail": f"Ollama 的回應無法辨識：{exc.message}"}
        return {**result, "base_url": target.url, "elapsed_ms": round((time.monotonic() - started) * 1000)}

    async def remove_copy(self) -> tuple[int, dict]:
        """Delete the target name the last push created, if the source still
        holds the same model. Returns the HTTP status and body."""
        with self._lock:
            run = self._run
            task = run.task if run is not None else None
            if task is None or task.status not in FINISHED or not task.copied or task.copy_removed:
                return 409, {"status": "not_offered",
                             "detail": "沒有可以移除的複本：只有推送結束後、由這次推送建立的複本可以在這裡移除"}
            if self._removing:
                return 409, {"status": "busy", "detail": "正在移除複本"}
            self._removing = True
        try:
            return await self._remove_copy(run)
        finally:
            with self._lock:
                self._removing = False

    async def _remove_copy(self, run: _Run) -> tuple[int, dict]:
        task = run.task
        target = OllamaTarget(task.base_url)
        key = canonical_model_name(task.target)
        reason = self._names_in_use().get(key)
        if reason:
            return 409, {"status": "in_use", "detail": f"{task.target} 正被其他工作使用：{reason}"}

        def work(deadline: _Deadline) -> str:
            deadline.step = "tags"
            data = request_json(target, "GET", "/api/tags", None, deadline)
            tags = data.get("models")
            entries = [item for item in tags if isinstance(item, dict)] if isinstance(tags, list) else []
            copy = next(
                (item for item in entries
                 if any(isinstance(value, str) and canonical_model_name(value) == key
                        for value in (item.get("name"), item.get("model")))),
                None,
            )
            if copy is None:
                raise PushRefused(404, "not_found", f"Ollama 上已經沒有 {task.target}")
            source = next((item for item in entries if task.source in (item.get("name"), item.get("model"))), None)
            if source is None or not copy.get("digest") or source.get("digest") != copy.get("digest"):
                raise PushRefused(
                    409, "source_missing",
                    f"{task.source} 已不在 Ollama 上，或已不是同一個模型；刪除 {task.target} 可能刪掉這個模型僅存的一份，"
                    "所以不在這裡移除。確定不需要時，請到模型清單自行刪除。",
                )
            # Checked again here: a task may have started meanwhile.
            reason = self._names_in_use().get(key)
            if reason:
                raise PushRefused(409, "in_use", f"{task.target} 正被其他工作使用：{reason}")
            name = _string(copy.get("name") or copy.get("model"), None) or task.target
            deadline.step = "delete"
            status, body = exchange(target, "DELETE", "/api/delete", {"model": name, "name": name}, deadline)
            check_answer(status, body)
            return name

        deadline = _Deadline(self.timeouts["copy"])
        try:
            name = await _bounded(work, deadline)
        except PushRefused as exc:
            if exc.status == "not_found":
                with self._lock:
                    task.copy_removed = True
                    self._log(run, f"Ollama 上已經沒有複本 {task.target}")
            return exc.status_code, {"status": exc.status, "detail": exc.message, "task": self.snapshot()}
        except OllamaUnreachable as exc:
            if deadline.step == "delete" and deadline.phase in ("send", "receive"):
                return 504, {"status": "unknown", "message": exc.message,
                             "detail": f"已送出刪除要求，但沒有收到 Ollama 的確認（{exc.message}）；"
                                       "請重新整理模型清單確認複本是否已刪除"}
            return 503, {"status": "unreachable", "reason": exc.reason, "message": exc.message,
                         "detail": f"找不到 Ollama：{exc.message}"}
        except OllamaAnswerError as exc:
            during = "刪除" if deadline.step == "delete" else "取得模型清單"
            return 502, {"status": "error", "http_status": exc.http_status, "message": exc.message,
                         "detail": f"Ollama 在{during}時回應錯誤：{exc.message}"}
        with self._lock:
            task.copy_removed = True
            self._log(run, f"已從 Ollama 移除複本 {name}（ollama.com 上的模型不受影響，{task.source} 仍在）")
        return 200, {"status": "ok", "removed": name, "task": self.snapshot()}
