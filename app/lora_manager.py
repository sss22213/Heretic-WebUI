# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from .task_stop import TaskStop

from huggingface_hub import snapshot_download

from .lora_merge import EXPERT_ABLATION_FILE
from .merge_prompt import (
    SAVED_SYSTEM, TEMPLATE_PATHS, MergePrompt, plan_prompt, preview_id, saved_system, templates,
)
from .ollama_import import OllamaClient, complete_safetensors_directory, format_bytes


# Architectures whose Safetensors adapters Ollama's converter accepts today.
# Anything else fails /api/create with "unsupported architecture" and must be
# merged into a full model first.
OLLAMA_ADAPTER_ARCHITECTURES = {
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "MixtralForCausalLM",
    "GemmaForCausalLM",
    "Gemma2ForCausalLM",
    "Gemma3ForCausalLM",
}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def adapter_supported_by_ollama(architectures: list[str]) -> bool:
    return bool(OLLAMA_ADAPTER_ARCHITECTURES.intersection(architectures))


def _normalize_model_name(value: str) -> str:
    tail = value.rsplit("/", 1)[-1]
    return re.sub(r"[^a-z0-9]+", "", tail.lower())


def suggest_merge_base(base_model: str | None, output_names: list[str]) -> str | None:
    """Pick the local output that most likely matches an adapter's base model."""
    if not base_model:
        return None
    normalized = _normalize_model_name(base_model)
    if not normalized:
        return None
    matches = [name for name in output_names if normalized in _normalize_model_name(name)]
    return sorted(matches, key=len)[0] if matches else None


def adapter_files(directory: Path) -> list[Path]:
    """Return only files understood by Ollama's adapter importer."""
    files = []
    for path in directory.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(directory)
        is_adapter_model = path.name.startswith("adapter_model") and path.suffix.lower() in {
            ".safetensors", ".bin", ".json"
        }
        if path.suffix.lower() == ".gguf" or path.name == "adapter_config.json" or is_adapter_model:
            files.append(relative)
    return sorted(files)


def inspect_adapter(directory: Path) -> dict:
    files = adapter_files(directory)
    gguf = [path for path in files if path.suffix.lower() == ".gguf"]
    config_paths = [path for path in files if path.name == "adapter_config.json"]
    weights = [
        path for path in files
        if path.name.startswith("adapter_model") and path.suffix.lower() in (".safetensors", ".bin")
    ]
    if not gguf and not (config_paths and weights):
        raise ValueError("下載內容不含完整的 LoRA adapter（需要 GGUF，或 adapter_config.json + adapter_model）")
    base_model = None
    rank = None
    lora_alpha = None
    if config_paths:
        try:
            config = json.loads((directory / config_paths[0]).read_text(encoding="utf-8"))
            value = config.get("base_model_name_or_path")
            base_model = value if isinstance(value, str) and value.strip() else None
            # Surfaced so the merge form can seed lora_alpha with the adapter's
            # own value and show the r it will be divided by.
            rank = config.get("r") if isinstance(config.get("r"), (int, float)) else None
            alpha = config.get("lora_alpha")
            lora_alpha = alpha if isinstance(alpha, (int, float)) else None
        except (OSError, ValueError, TypeError):
            pass
    return {
        "format": "gguf" if gguf else "safetensors",
        "base_model": base_model,
        "r": rank,
        "lora_alpha": lora_alpha,
        # Part of the edit that only merging applies (see lora_merge.py).
        "expert_ablation": bool(config_paths)
        and (directory / config_paths[0].parent / EXPERT_ABLATION_FILE).is_file(),
        "files": [path.as_posix() for path in files],
        "size": sum((directory / path).stat().st_size for path in files),
    }


def resolve_merge_base(
    base_output: str, output_dir: Path, models_dir: Path | None
) -> tuple[Path | None, str | None]:
    base_output = base_output.strip()
    if ":" in base_output:
        raise ValueError(
            "Ollama 模型（GGUF）無法作為合併基底；請輸入 outputs 名稱、"
            "/models 路徑，或 Hugging Face model ID（例：Qwen/Qwen3.6-27B）"
        )
    hf_repo: str | None = None
    base: Path | None
    if base_output.startswith("/"):
        # Path form: a manually entered model directory (e.g. /models/my-model).
        if models_dir is None:
            raise ValueError("此部署不支援路徑形式的基底模型")
        base = Path(base_output).resolve()
        if not base.is_relative_to(models_dir.resolve()):
            raise ValueError(f"路徑形式的基底模型必須位於 {models_dir} 內")
    elif re.fullmatch(r"[\w.-]+/[\w.-]+", base_output):
        # Hugging Face repo ID: downloaded to the HF cache by the worker.
        hf_repo = base_output
        base = None
    elif "/" in base_output:
        raise ValueError("Hugging Face model ID 格式應為 organization/repository")
    else:
        base = (output_dir / base_output).resolve()
        if base.parent != output_dir.resolve():
            raise ValueError("無效的基底 output 名稱")
    return base, hf_repo


def preview_merge_prompt(
    base_output: str, output_dir: Path, models_dir: Path, hf_token: str | None
) -> dict:
    base, repo = resolve_merge_base(base_output, output_dir, models_dir)
    if repo:
        # Only template sources, including the Qwen4 encoder as plain text.
        try:
            base = Path(snapshot_download(repo_id=repo, token=hf_token, allow_patterns=TEMPLATE_PATHS))
        except Exception as exc:
            raise ValueError("無法下載模板，請確認 Hugging Face 模型 ID 和存取權限") from exc
    elif base is None or not complete_safetensors_directory(base):
        raise ValueError("找不到完整的基底模型")
    assert base is not None
    files = templates(base, hf_cache=bool(repo))
    return {
        "original": files[0].slot.original,
        "files": [file.name for file in files],
        "preview_id": preview_id(files),
    }


@dataclass
class LoRATask:
    id: str
    operation: str
    status: str
    created_at: str
    lora_name: str
    repo_id: str | None = None
    revision: str | None = None
    model_name: str | None = None
    base_model: str | None = None
    base_url: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    phase: str = "queued"
    current_file: str | None = None
    bytes_completed: int = 0
    bytes_total: int = 0
    error: str | None = None
    output_name: str | None = None
    lora_alpha: float | None = None
    # Set when a rename of the merged output moved this record to its new name
    # (see record_recency in app/ollama_import.py).
    output_renamed_at: str | None = None


class LoRAManager:
    DOWNLOAD_PATTERNS = [
        "*.gguf", "**/*.gguf",
        "adapter_config.json", "**/adapter_config.json",
        "adapter_model*.safetensors", "**/adapter_model*.safetensors",
        "adapter_model*.bin", "**/adapter_model*.bin",
        "adapter_model*.json", "**/adapter_model*.json",
        EXPERT_ABLATION_FILE, f"**/{EXPERT_ABLATION_FILE}",
        "README*", "LICENSE*",
    ]

    def __init__(self, data_dir: Path, output_dir: Path | None = None) -> None:
        self.root = data_dir / "loras"
        self.tasks_dir = data_dir / "lora_tasks"
        # Heretic jobs with export_strategy=adapter save into the outputs
        # directory; those adapters are offered for merging without copying.
        self.output_root = output_dir.resolve() if output_dir else None
        self.root.mkdir(parents=True, exist_ok=True)
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.stop = TaskStop(self.lock)
        self.current: LoRATask | None = None
        self._load_latest()

    @staticmethod
    def validate_name(value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,120}", value):
            raise ValueError("LoRA 名稱只能包含英數字、點、底線與連字號")
        return value

    def _load_latest(self) -> None:
        paths = sorted(self.tasks_dir.glob("*/task.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        if not paths:
            return
        try:
            task = LoRATask(**json.loads(paths[0].read_text(encoding="utf-8")))
            if task.status in ("queued", "running"):
                task.status = "failed"
                task.phase = "failed"
                task.error = "Web 服務重啟，LoRA 作業已中斷，請重新執行。"
                task.finished_at = utc_now()
                self._persist(task)
            self.current = task
        except (OSError, ValueError, TypeError):
            pass

    def _persist(self, task: LoRATask) -> None:
        directory = self.tasks_dir / task.id
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / "task.json.tmp"
        temporary.write_text(json.dumps(asdict(task), ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(directory / "task.json")

    def _log(self, task: LoRATask, message: str) -> None:
        with self.lock:
            directory = self.tasks_dir / task.id
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "run.log").open("a", encoding="utf-8") as handle:
                handle.write(message.rstrip() + "\n")
            self._persist(task)

    def _new_task(self, operation: str, name: str, **values) -> LoRATask:
        with self.lock:
            if self.current and self.current.status in ("queued", "running"):
                raise RuntimeError("已有 LoRA 作業正在執行")
            task = LoRATask(
                id=uuid.uuid4().hex[:12], operation=operation, status="queued",
                created_at=utc_now(), lora_name=name, **values,
            )
            self.current = task
            self._persist(task)
            return task

    def list(self) -> list[dict]:
        results = []
        for directory in sorted(self.root.iterdir()) if self.root.exists() else []:
            if not directory.is_dir() or directory.name.startswith("."):
                continue
            try:
                metadata = json.loads((directory / "lora.json").read_text(encoding="utf-8"))
                details = inspect_adapter(directory)
                results.append({**metadata, **details, "name": directory.name, "source": "library"})
            except (OSError, ValueError, TypeError):
                continue
        if self.output_root is not None and self.output_root.exists():
            for directory in sorted(self.output_root.iterdir()):
                if not directory.is_dir() or directory.name.startswith("."):
                    continue
                # Only adapter-style outputs; merged full models are skipped
                # before the (potentially large) directory scan.
                if not (directory / "adapter_config.json").is_file():
                    continue
                try:
                    details = inspect_adapter(directory)
                except (OSError, ValueError, TypeError):
                    continue
                results.append({**details, "name": directory.name, "source": "outputs"})
        return results

    def get_task(self) -> dict | None:
        with self.lock:
            if self.current is None:
                return None
            result = asdict(self.current)
            log = self.tasks_dir / self.current.id / "run.log"
            result["log"] = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
            return result

    def start_download(
        self,
        repo_id: str,
        revision: str,
        name: str,
        token: str | None,
        filename: str | None,
    ) -> LoRATask:
        name = self.validate_name(name)
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id.strip()):
            raise ValueError("Hugging Face repo ID 格式應為 organization/repository")
        if (self.root / name).exists():
            raise RuntimeError("同名 LoRA 已存在，請先刪除或使用其他名稱")
        task = self._new_task(
            "download", name, repo_id=repo_id.strip(), revision=revision.strip() or "main"
        )
        threading.Thread(target=self._download, args=(task.id, token, filename), daemon=True).start()
        return task

    def _download(self, task_id: str, token: str | None, filename: str | None) -> None:
        with self.lock:
            task = self.current
            if task is None or task.id != task_id:
                return
            task.status = "running"
            task.phase = "downloading"
            task.started_at = utc_now()
            self._persist(task)
        staging = self.root / f".{task.lora_name}.{task.id}.partial"
        destination = self.root / task.lora_name
        try:
            patterns = list(self.DOWNLOAD_PATTERNS)
            if filename:
                filename = filename.strip().lstrip("/")
                if ".." in Path(filename).parts:
                    raise ValueError("無效的檔案名稱")
                patterns = [filename, "adapter_config.json", "**/adapter_config.json", "README*", "LICENSE*"]
            self._log(task, f"從 Hugging Face 下載：{task.repo_id}@{task.revision}")
            shutil.rmtree(staging, ignore_errors=True)
            snapshot_download(
                repo_id=task.repo_id,
                revision=task.revision,
                token=token,
                local_dir=staging,
                allow_patterns=patterns,
            )
            details = inspect_adapter(staging)
            metadata = {
                "repo_id": task.repo_id,
                "revision": task.revision,
                "downloaded_at": utc_now(),
            }
            (staging / "lora.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            staging.replace(destination)
            with self.lock:
                task.bytes_total = details["size"]
                task.bytes_completed = details["size"]
                task.status = "completed"
                task.phase = "completed"
                task.finished_at = utc_now()
                self._log(task, f"下載完成：{len(details['files'])} 個 adapter 檔案，共 {format_bytes(details['size'])}")
        except Exception as exc:
            shutil.rmtree(staging, ignore_errors=True)
            with self.lock:
                task.status = "failed"
                task.phase = "failed"
                task.error = str(exc)
                task.finished_at = utc_now()
                self._log(task, f"錯誤：{exc}")

    def delete(self, name: str, source: str = "library") -> dict:
        name = self.validate_name(name)
        root = self.output_root if source == "outputs" else self.root
        if root is None:
            raise ValueError("此部署不支援 outputs 來源的 adapter")
        with self.lock:
            if self.current and self.current.status in ("queued", "running") and self.current.lora_name == name:
                raise RuntimeError("此 LoRA 正在使用中，無法刪除")
            directory = (root / name).resolve()
            if directory.parent != root.resolve() or not directory.is_dir():
                raise ValueError("找不到 LoRA")
            # Refuse anything that is not an adapter, so a merged full model in
            # outputs can never be removed through the LoRA page.
            inspect_adapter(directory)
            size = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
            shutil.rmtree(directory)
            return {"name": name, "deleted_bytes": size, "source": source}

    def start_import(self, name: str, model_name: str, base_model: str, base_url: str) -> LoRATask:
        name = self.validate_name(name)
        directory = (self.root / name).resolve()
        if directory.parent != self.root.resolve() or not directory.is_dir():
            raise ValueError("找不到 LoRA")
        details = inspect_adapter(directory)
        if details["expert_ablation"]:
            raise ValueError(
                "這個 adapter 附有 routed experts 的消融檔，Ollama 的 adapter 匯入不會套用它；"
                "請先合併為完整模型"
            )
        task = self._new_task(
            "import", name, model_name=model_name, base_model=base_model,
            base_url=base_url.rstrip("/"), bytes_total=details["size"],
        )
        threading.Thread(target=self._import, args=(task.id,), daemon=True).start()
        return task

    def _import(self, task_id: str) -> None:
        with self.lock:
            task = self.current
            if task is None or task.id != task_id:
                return
            task.status = "running"
            task.phase = "uploading"
            task.started_at = utc_now()
            self._persist(task)
        try:
            directory = self.root / task.lora_name
            files = adapter_files(directory)
            client = OllamaClient(task.base_url or "")
            version = client.version().get("version", "未知")
            self._log(task, f"已連線至 Ollama {version}；基底模型：{task.base_model}")
            digests = {}
            completed = 0
            for relative in files:
                path = directory / relative
                task.current_file = relative.as_posix()
                digest_hash = hashlib.sha256()
                with path.open("rb") as handle:
                    while chunk := handle.read(8 * 1024 * 1024):
                        digest_hash.update(chunk)
                digest = f"sha256:{digest_hash.hexdigest()}"
                digests[relative.as_posix()] = digest
                if not client.blob_exists(digest):
                    self._log(task, f"上傳：{relative} ({format_bytes(path.stat().st_size)})")
                    client.upload_blob(
                        path,
                        digest,
                        lambda sent, _total, done=completed: self._progress(task, done + sent),
                    )
                completed += path.stat().st_size
                self._progress(task, completed)
            task.phase = "creating"
            task.current_file = None
            self._persist(task)
            self._log(task, f"建立 Ollama 模型：{task.model_name}")
            response = client.create(
                task.model_name or "",
                {},
                None,
                from_model=task.base_model,
                adapters=digests,
            )
            if response.get("status") != "success":
                raise RuntimeError(f"Ollama 未回報成功：{response}")
            with self.lock:
                task.status = "completed"
                task.phase = "completed"
                task.finished_at = utc_now()
                self._log(task, f"匯入完成：{task.model_name}")
        except Exception as exc:
            with self.lock:
                task.status = "failed"
                task.phase = "failed"
                task.error = str(exc)
                task.finished_at = utc_now()
                self._log(task, f"錯誤：{exc}")

    def _progress(self, task: LoRATask, completed: int) -> None:
        with self.lock:
            task.bytes_completed = completed
            self._persist(task)

    def start_merge(
        self,
        name: str,
        base_output: str,
        output_name: str,
        output_dir: Path,
        models_dir: Path | None = None,
        hf_token: str | None = None,
        source: str = "library",
        lora_alpha: float | None = None,
        strategy: str = "auto",
        prompt: MergePrompt | None = None,
    ) -> LoRATask:
        name = self.validate_name(name)
        output_name = self.validate_name(output_name)
        if lora_alpha is not None and not lora_alpha > 0:
            raise ValueError("lora_alpha 必須大於 0")
        if strategy not in ("auto", "patch"):
            raise ValueError("無效的合併方式")
        adapter_root = self.output_root if source == "outputs" else self.root
        if adapter_root is None:
            raise ValueError("此部署不支援 outputs 來源的 adapter")
        directory = (adapter_root / name).resolve()
        if directory.parent != adapter_root.resolve() or not directory.is_dir():
            raise ValueError("找不到 LoRA")
        details = inspect_adapter(directory)
        if details["format"] != "safetensors":
            raise ValueError("只有 Safetensors adapter 可以合併；GGUF adapter 請直接匯入 Ollama")
        base_output = base_output.strip()
        base, hf_repo = resolve_merge_base(base_output, output_dir, models_dir)
        if base is not None and not complete_safetensors_directory(base):
            raise ValueError("找不到完整的基底模型（需含全部 Safetensors 分片）")
        destination = (output_dir / output_name).resolve()
        if destination.parent != output_dir.resolve() or destination.name.startswith("."):
            raise ValueError("無效的輸出名稱")
        if destination.exists():
            raise ValueError("同名 output 已存在，請使用其他名稱")
        if base is not None:
            self._check_merge_disk_space(base, output_dir)
        with self.lock:
            # Again under the lock: a saved model can be renamed (main.py's
            # rename_output holds this lock) until the task exists.
            if base is not None and not complete_safetensors_directory(base):
                raise ValueError("找不到完整的基底模型（需含全部 Safetensors 分片）")
            if destination.exists():
                raise ValueError("同名 output 已存在，請使用其他名稱")
            task = self._new_task(
                "merge", name, base_model=base_output, output_name=output_name, lora_alpha=lora_alpha
            )
        threading.Thread(
            target=self._merge,
            args=(task.id, directory, base, output_dir, hf_repo, hf_token, lora_alpha, strategy, prompt),
            daemon=True,
        ).start()
        return task

    @staticmethod
    def _check_merge_disk_space(base: Path, output_dir: Path) -> None:
        base_size = sum(
            path.stat().st_size for path in base.rglob("*.safetensors") if path.is_file()
        )
        free = shutil.disk_usage(output_dir).free
        if free < int(base_size * 1.05):
            raise RuntimeError(
                f"合併空間不足：預估需要 {format_bytes(int(base_size * 1.05))}，"
                f"目前只有 {format_bytes(free)} 可用。"
            )

    def _merge(
        self,
        task_id: str,
        adapter_dir: Path,
        base: Path | None,
        output_dir: Path,
        hf_repo: str | None = None,
        hf_token: str | None = None,
        lora_alpha: float | None = None,
        strategy: str = "auto",
        prompt: MergePrompt | None = None,
    ) -> None:
        with self.lock:
            task = self.current
            if task is None or task.id != task_id:
                return
            task.status = "running"
            task.phase = "merging"
            task.started_at = utc_now()
            self._persist(task)
        staging = output_dir / f".merge-{task.id}"
        try:
            self.stop.check(task)
            if hf_repo is not None:
                with self.lock:
                    task.phase = "downloading"
                    self._persist(task)
                self._log(task, f"從 Hugging Face 下載基底模型：{hf_repo}（使用快取，支援續傳）…")
                base = Path(
                    snapshot_download(
                        repo_id=hf_repo,
                        token=hf_token,
                        ignore_patterns=["*.gguf", "*.pth", "original/*", "consolidated*"],
                    )
                )
                if not complete_safetensors_directory(base):
                    raise RuntimeError("下載內容不含完整的 Safetensors 權重，無法作為合併基底")
                self._check_merge_disk_space(base, output_dir)
                self._log(task, f"基底模型就緒：{base}")
                with self.lock:
                    task.phase = "merging"
                    self._persist(task)
            assert base is not None
            plan = plan_prompt(base, prompt, hf_cache=bool(hf_repo)) if prompt else None
            command = [
                sys.executable, "-u", "-m", "app.lora_merge",
                "--base", str(base),
                "--adapter", str(adapter_dir),
                "--output", str(staging),
            ]
            if lora_alpha is not None:
                command += ["--lora-alpha", f"{lora_alpha:g}"]
                self._log(task, f"以 lora_alpha = {lora_alpha:g} 覆寫 adapter 設定（有效強度 = lora_alpha ÷ r）")
            if strategy == "patch":
                # The base of a low-VRAM MoE job holds tensors that loading and
                # saving the model again would drop or lay out anew (Qwen4's MTP
                # head, its fused experts), with or without an expert ablation.
                command += ["--strategy", "patch"]
                self._log(task, "此 adapter 來自低 VRAM MoE 任務，以直接改寫權重檔的方式合併")
            self._log(task, f"執行：{shlex.join(command)}")
            self.stop.check(task)
            shutil.rmtree(staging, ignore_errors=True)
            try:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                raise RuntimeError(f"無法啟動合併程序：{exc}") from exc
            assert process.stdout is not None
            if self.stop.wait(task, process, lambda line: self._log(task, line.rstrip())) != 0:
                raise RuntimeError(f"合併程序失敗（exit code {process.returncode}）")
            if not complete_safetensors_directory(staging):
                raise RuntimeError("合併程序未產生完整的模型輸出")
            if plan:
                plan.apply(staging)
                self._log(task, f"已套用系統提示詞設定（{plan.options.mode}），修改 {len(plan.files)} 份模板")
            elif hf_repo is None and saved_system(base):
                # Hidden files are skipped by copy_auxiliary_files. Carry an existing
                # local preference when a subsequent merge leaves the prompt alone.
                shutil.copyfile(base / SAVED_SYSTEM, staging / SAVED_SYSTEM)
            with self.lock:
                self.stop.check(task)
                staging.replace(output_dir / (task.output_name or ""))
                task.status = "completed"
                task.phase = "completed"
                task.finished_at = utc_now()
                self._log(task, f"合併完成：{task.output_name}（可從「模型與 Ollama」頁面匯入）")
        except Exception as exc:
            shutil.rmtree(staging, ignore_errors=True)
            with self.lock:
                if self.stop.requested == task.id:
                    task.status = task.phase = "cancelled"
                    task.finished_at = utc_now()
                    self._log(task, "任務已取消")
                    return
                task.status = "failed"
                task.phase = "failed"
                task.error = str(exc)
                task.finished_at = utc_now()
                self._log(task, f"錯誤：{exc}")
