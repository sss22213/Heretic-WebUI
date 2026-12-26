# SPDX-License-Identifier: AGPL-3.0-or-later
"""Edit a known system prompt slot without evaluating model-supplied Jinja."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class MergePrompt(BaseModel):
    mode: Literal["keep", "append", "replace", "remove"] = "keep"
    text: str = Field(default="", max_length=12000)
    backup: bool = True
    sync_ollama: bool = True
    preview_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_text(self):
        self.text = self.text.strip().replace("\r\n", "\n").replace("\r", "\n")
        if self.mode in ("append", "replace") and not self.text:
            raise ValueError("附加或取代時請填寫新的系統提示詞")
        if self.mode in ("keep", "remove") and self.text:
            raise ValueError("保留或移除時不需要新的系統提示詞")
        return self


QWEN_ENCODER = "encoding_qwen4.py"
TEMPLATE_PATHS = [QWEN_ENCODER] + [
    prefix + filename
    for prefix in ("", "tokenizer-compat/")
    for filename in ("chat_template.jinja", "tokenizer_config.json", "chat_template.json")
]
SAVED_SYSTEM = ".heretic-system.json"
MAX_FILE = 4 * 1024 * 1024
# Match a single quoted literal, never an expression or the following fields.
_LITERAL = r"""(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")"""
_MUSE = re.compile(
    r"{%-?\s*set\s+sys\s*=\s*namespace\s*\(\s*parts\s*=\s*\[\s*"
    rf"(?:(?P<text>{_LITERAL})\s*,\s*)?(?=['\"]Knowledge cutoff: ['\"]\s*~\s*cutoff_date)"
)
_ASSIGNMENT = re.compile(
    r"{%-?\s*set\s+(?:default_system_prompt|system_prompt|system_message)\s*=\s*"
    rf"(?P<text>{_LITERAL})(?=\s*-?%}})"
)
# A default inserted into a template with a system role but no fixed prompt.
# Recognise it again when the output becomes the base for another merge.
_PREFIX = "{% if messages and messages[0]['role'] not in ['system', 'developer'] %}{% set messages = [{'role': 'system', 'content': "
_SUFFIX = "}] + messages %}{% endif %}"
_DEFAULT = re.compile(re.escape(_PREFIX) + rf"(?P<text>{_LITERAL})" + re.escape(_SUFFIX))

# Qwen4's native processor delegates to the Python encoder and rejects a
# root-level Jinja template. Add a normal message after role normalization,
# before the encoder prepends its own reasoning and tool instructions.
_QWEN_ANCHOR = "        msgs = self.normalize_messages(messages, preserve_thinking=preserve_thinking)"
_QWEN_IF = '        if msgs and msgs[0].get("role") != "system":  # Heretic default system prompt'
_QWEN_INSERT = '            msgs.insert(0, {"role": "system", "content": '
_QWEN_DEFAULT = re.compile(
    re.escape(_QWEN_IF) + r"\r?\n" + re.escape(_QWEN_INSERT) + rf"(?P<text>{_LITERAL})\}}\)\r?\n"
)


def _qwen_slot(source: str) -> PromptSlot:
    if ("class Qwen4ChatEncoder:" not in source or source.count(_QWEN_ANCHOR) != 1
            or "self.REASONING_INSTRUCTIONS.get(reasoning_effort)" not in source):
        raise ValueError("無法辨識此版本的 Qwen4 原生對話編碼器")
    start = source.find("\n", source.index(_QWEN_ANCHOR)) + 1
    if not start:
        raise ValueError("Qwen4 對話編碼器不完整")
    match = _QWEN_DEFAULT.match(source, start)
    if match:
        return PromptSlot(ast.literal_eval(match["text"]), start, match.end(), "qwen4")
    if "# Heretic default system prompt" in source:
        raise ValueError("Qwen4 的自訂系統提示詞區塊已變更，無法安全修改")
    return PromptSlot("", start, start, "qwen4")


def _literal(text: str) -> str:
    # Always quote user text as data inside a Jinja expression.
    return json.dumps(text, ensure_ascii=False).replace("{", r"\u007b").replace("}", r"\u007d")


@dataclass
class PromptSlot:
    original: str
    start: int
    end: int
    kind: str

    def edit(self, template: str, text: str) -> str:
        replacement = _literal(text)
        if self.kind == "muse":
            replacement = replacement + ", " if text else ""
        elif self.kind == "default":
            replacement = _PREFIX + replacement + _SUFFIX if text else ""
        elif self.kind == "qwen4":
            newline = "\r\n" if "\r\n" in template else "\n"
            replacement = _QWEN_IF + newline + _QWEN_INSERT + ascii(text) + "})" + newline if text else ""
        return template[:self.start] + replacement + template[self.end:]


def _slot(template: str) -> PromptSlot:
    match = _MUSE.search(template)
    if match:
        # Only the identity, never cutoff, date, reasoning, tools or runtime messages.
        original = ast.literal_eval(match["text"]) if match["text"] else ""
        return PromptSlot(original, match.start("text") if match["text"] else match.end(), match.end(), "muse")
    match = _DEFAULT.match(template)
    if match:
        return PromptSlot(ast.literal_eval(match["text"]), 0, match.end(), "default")
    matches = list(_ASSIGNMENT.finditer(template))
    if len(matches) == 1:
        match = matches[0]
        return PromptSlot(ast.literal_eval(match["text"]), *match.span("text"), "literal")
    if (not matches and "messages" in template and re.search(r"""['"]system['"]""", template)
            and not re.search(r"(?i)\byou are\b|set\s+(?:default_)?system_(?:message|prompt)\s*=", template)):
        return PromptSlot("", 0, 0, "default")
    raise ValueError("無法安全辨識此模板的系統提示詞，請關閉自訂或在 Ollama Modelfile 設定 SYSTEM")


def _template_field(config: dict) -> tuple[dict, str] | None:
    value = config.get("chat_template")
    if isinstance(value, str) and value.strip():
        return config, "chat_template"
    if isinstance(value, dict) and isinstance(value.get("default"), str):
        return value, "default"
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict) and item.get("name") == "default" and isinstance(item.get("template"), str):
                return item, "template"
    return None


@dataclass
class Template:
    name: str
    content: bytes
    config: dict | None
    field: tuple[dict, str] | None
    template: str
    slot: PromptSlot

    def render_edit(self, prompt: str) -> bytes:
        updated = self.slot.edit(self.template, prompt)
        if self.field is not None:
            obj, key = self.field
            obj[key] = updated
            updated = json.dumps(self.config, indent=2, ensure_ascii=False) + "\n"
        return updated.encode("utf-8")


def templates(base: Path, *, hf_cache: bool = False) -> list[Template]:
    result = []
    # Snapshot files are symlinks into the repo's blobs directory.
    root = base.parent.parent if hf_cache and base.parent.name == "snapshots" else base
    for name in TEMPLATE_PATHS:
        path = base / name
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(root.resolve()) or path.stat().st_size > MAX_FILE:
            raise ValueError(f"模板檔案超過 4 MiB 或路徑無效（{name}）")
        content = path.read_bytes()
        field = config = None
        try:
            text = content.decode("utf-8")
            if name.endswith(".json"):
                config = json.loads(text)
                if not isinstance(config, dict):
                    raise ValueError(f"無法辨識模板設定（{name}）")
                field = _template_field(config)
                if not field:
                    continue
                text = field[0][field[1]]
            slot = _qwen_slot(text) if name == QWEN_ENCODER else _slot(text)
        except (SyntaxError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"無法讀取模板（{name}）") from exc
        result.append(Template(name, content, config, field, text, slot))
    if not result:
        raise ValueError("基底模型沒有可編輯的對話模板，請關閉自訂或在 Ollama 設定 SYSTEM")
    if any(t.slot.original != result[0].slot.original for t in result):
        raise ValueError("多份對話模板的預設系統提示詞不一致，無法自動修改")
    return result


def preview_id(files: list[Template]) -> str:
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode())
        digest.update(hashlib.sha256(file.content).digest())
    return digest.hexdigest()


def system_directive(text: str) -> str:
    if not text:
        return ""
    if '"""' in text:
        raise ValueError('提示詞含有連續三個雙引號，請修改內容或關閉 Ollama 同步')
    if len(text.encode("utf-8")) > 60000:
        raise ValueError("提示詞過長，請縮短內容或關閉 Ollama 同步")
    return 'SYSTEM """' + text + '"""'


def saved_system(directory: Path) -> str:
    path = directory / SAVED_SYSTEM
    try:
        if directory.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_FILE:
            return ""
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict) and isinstance(value.get("system"), str):
            return system_directive(value["system"])
    except (OSError, ValueError, RecursionError):
        pass
    return ""


@dataclass
class PromptPlan:
    files: list[Template]
    text: str
    options: MergePrompt

    def apply(self, staging: Path) -> None:
        for file in self.files:
            target = staging / file.name
            if target.read_bytes() != file.content:
                raise ValueError(f"合併期間模板已變更（{file.name}），請重新確認基底")
            if self.options.backup:
                (target.parent / f".{target.name}.bak").write_bytes(file.content)
            # HF sources may be read-only. Replace the staged copy, never the base.
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(file.render_edit(self.text))
            temporary.replace(target)
        (staging / SAVED_SYSTEM).unlink(missing_ok=True)
        if self.options.sync_ollama and self.text:
            (staging / SAVED_SYSTEM).write_text(
                json.dumps({"system": self.text}, ensure_ascii=False), encoding="utf-8"
            )


def plan_prompt(base: Path, options: MergePrompt, *, hf_cache: bool = False) -> PromptPlan:
    files = templates(base, hf_cache=hf_cache)
    if options.preview_id and options.preview_id != preview_id(files):
        raise ValueError("基底模板與預覽不同，請重新選擇基底並確認提示詞")
    original = files[0].slot.original
    if options.mode == "keep":
        text = original
    elif options.mode == "append" and original:
        text = original + "\n\n" + options.text
    else:
        text = options.text
    if options.sync_ollama:
        system_directive(text)
    return PromptPlan(files if text != original else [], text, options)


# An in-place edit keeps one undo step. This is separate from the original
# template .bak files that may already be present from a LoRA merge.
PREVIOUS_PROMPT = ".heretic-previous-prompt.json"


class PromptEdit(BaseModel):
    preview_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    text: str = Field(max_length=12000)
    sync_ollama: bool = True

    @model_validator(mode="after")
    def normalize(self):
        self.text = self.text.strip().replace("\r\n", "\n").replace("\r", "\n")
        if "\x00" in self.text:
            raise ValueError("提示詞不可包含空字元")
        return self


class PromptChanged(ValueError):
    pass


def _read_optional(path: Path) -> bytes | None:
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_size > MAX_FILE)):
        raise ValueError(f"提示詞檔案無效（{path.name}）")
    return path.read_bytes() if path.exists() else None


def _current_prompt(base: Path) -> tuple[dict, list[Template], bytes | None, bytes | None]:
    if base.is_symlink() or (base / "tokenizer-compat").is_symlink() or any(
        (base / name).is_symlink() for name in TEMPLATE_PATHS
    ):
        raise ValueError("模型或模板含有符號連結，無法直接編輯")
    files = templates(base)
    original = files[0].slot.original
    saved = _read_optional(base / SAVED_SYSTEM)
    backup = _read_optional(base / PREVIOUS_PROMPT)
    revision = hashlib.sha256(preview_id(files).encode())
    for data in (saved, backup):
        revision.update(b"-" if data is None else hashlib.sha256(data).digest())
    previous = None
    if backup is not None:
        record = json.loads(backup)
        if not isinstance(record, dict) or not isinstance(record.get("text"), str):
            raise ValueError("無法辨識上一版的提示詞備份")
        previous = {"text": record["text"], "sync_ollama": bool(record.get("sync_ollama"))}
    return ({
        "preview_id": revision.hexdigest(), "original": original,
        "files": [file.name for file in files], "previous": previous,
        "sync_ollama": bool(saved_system(base)) if backup is not None else True,
        "has_system": saved is not None,
    }, files, saved, backup)


def output_prompt(base: Path) -> dict:
    return _current_prompt(base)[0]


def _commit_prompt(base: Path, changes: dict[str, tuple[bytes | None, bytes | None]]) -> None:
    # Stage every write before replacing any file, including the previous
    # versions needed to roll back a failure midway through a multi-file edit.
    with tempfile.TemporaryDirectory(prefix=".prompt-edit-", dir=base) as tmp:
        pending = []
        for i, (name, (before, after)) in enumerate(changes.items()):
            if before == after:
                continue
            target = base / name
            if _read_optional(target) != before:
                raise PromptChanged("檔案已變更，請重新開啟提示詞編輯器")
            old = Path(tmp) / f"{i}.old"
            new = Path(tmp) / f"{i}.new"
            if before is not None:
                old.write_bytes(before)
                old.chmod(target.stat().st_mode & 0o777)
            if after is not None:
                new.write_bytes(after)
                new.chmod(target.stat().st_mode & 0o777 if before is not None else 0o600)
            pending.append((target, old, new))
        applied = []
        try:
            for target, old, new in pending:
                if new.exists():
                    new.replace(target)
                else:
                    target.unlink()
                applied.append((target, old))
        except OSError:
            for target, old in reversed(applied):
                if old.exists():
                    old.replace(target)
                else:
                    target.unlink(missing_ok=True)
            raise


def edit_output_prompt(base: Path, edit: PromptEdit) -> dict:
    current, files, saved, backup = _current_prompt(base)
    if edit.preview_id != current["preview_id"]:
        raise PromptChanged("提示詞已被修改，請重新開啟編輯器確認最新內容")
    new_system = None
    if edit.text and edit.sync_ollama:
        system_directive(edit.text)
        new_system = json.dumps({"system": edit.text}, ensure_ascii=False).encode()
    changes = {}
    if current["original"] != edit.text:
        for file in files:
            updated = file.render_edit(edit.text)
            if len(updated) > MAX_FILE:
                raise ValueError(f"更新後的模板超過 4 MiB（{file.name}）")
            changes[file.name] = (file.content, updated)
    elif saved == new_system:
        return current
    previous = {"text": current["original"], "sync_ollama": saved is not None}
    changes[SAVED_SYSTEM] = (saved, new_system)
    changes[PREVIOUS_PROMPT] = (backup, json.dumps(previous, ensure_ascii=False).encode())
    _commit_prompt(base, changes)
    return output_prompt(base)
