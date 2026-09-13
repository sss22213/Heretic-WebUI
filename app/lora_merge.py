# SPDX-License-Identifier: AGPL-3.0-or-later
"""Merge a PEFT LoRA adapter into a full model.

Runs as a subprocess (`python -u -m app.lora_merge`) so the heavy
torch/transformers/peft imports and the multi-GB weight load never happen
inside the web worker process.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path


def auxiliary_files(base: Path, output: Path) -> list[Path]:
    """Base-model files to copy alongside the merged weights.

    save_pretrained only writes config and weights; tokenizer, processor and
    chat template files must come from the base model. Weight shards and
    files already produced by save_pretrained are excluded.
    """
    results = []
    for path in sorted(base.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix == ".safetensors" or path.name == "model.safetensors.index.json":
            continue
        if (output / path.name).exists():
            continue
        results.append(path)
    return results


def model_class_name(base: Path) -> str | None:
    try:
        config = json.loads((base / "config.json").read_text(encoding="utf-8"))
        architectures = config.get("architectures", [])
        return architectures[0] if architectures and isinstance(architectures[0], str) else None
    except (OSError, ValueError, TypeError, IndexError):
        return None


def lora_scaling(r: float, lora_alpha: float, use_rslora: bool = False) -> float:
    """PEFT's effective multiplier on the adapter delta (see LoraLayer.update_layer)."""
    return lora_alpha / math.sqrt(r) if use_rslora else lora_alpha / r


def adapter_config(adapter: Path, lora_alpha: float | None):
    """The PEFT config to load the adapter with, alpha overridden when asked.

    lora_alpha only enters PEFT through scaling = alpha / r applied to B·A, so
    lowering it merges a proportionally weaker adapter: a linear blend between
    the base weights and the fully applied adapter.
    """
    from peft import LoraConfig

    config = LoraConfig.from_pretrained(adapter)
    stored = config.lora_alpha
    if lora_alpha is not None:
        if config.alpha_pattern:
            print(
                f"注意：adapter 的 alpha_pattern {config.alpha_pattern} 會優先於全域 lora_alpha，"
                "這些層不受覆寫影響",
                flush=True,
            )
        config.lora_alpha = lora_alpha
    print(
        f"LoRA r = {config.r}，lora_alpha = {config.lora_alpha}"
        + (f"（adapter 原值 {stored}）" if lora_alpha is not None and lora_alpha != stored else "")
        + f"，有效縮放 = {lora_scaling(config.r, config.lora_alpha, config.use_rslora):.4f}",
        flush=True,
    )
    return config


def load_base_model(base: Path):
    import torch
    import transformers

    candidates = []
    architecture = model_class_name(base)
    if architecture and hasattr(transformers, architecture):
        # Instantiate the exact class from config.json so the module tree (and
        # therefore the PEFT target-module paths) matches the one the adapter
        # was trained against. Auto classes may resolve a multimodal config to
        # its text-only variant and silently drop weights.
        candidates.append(getattr(transformers, architecture))
    candidates.extend(
        [transformers.AutoModelForCausalLM, transformers.AutoModelForImageTextToText, transformers.AutoModel]
    )
    last_error: Exception | None = None
    for cls in candidates:
        try:
            print(f"載入基底模型（{cls.__name__}, bfloat16, CPU）…", flush=True)
            return cls.from_pretrained(
                base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
            )
        except Exception as exc:  # noqa: BLE001 - try the next loader class
            last_error = exc
            print(f"{cls.__name__} 無法載入：{exc}", flush=True)
    raise RuntimeError(f"無法載入基底模型：{last_error}")


def merge(base: Path, adapter: Path, output: Path, lora_alpha: float | None = None) -> None:
    from peft import PeftModel

    config = adapter_config(adapter, lora_alpha)
    model = load_base_model(base)
    print("套用 LoRA adapter…", flush=True)
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False, config=config)
    print("合併權重（merge_and_unload）…", flush=True)
    model = model.merge_and_unload()
    output.mkdir(parents=True, exist_ok=True)
    print(f"寫入合併後模型：{output}", flush=True)
    model.save_pretrained(output, safe_serialization=True)
    for path in auxiliary_files(base, output):
        print(f"複製附屬檔案：{path.name}", flush=True)
        shutil.copy2(path, output / path.name)
    print("合併完成", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="基底模型目錄")
    parser.add_argument("--adapter", type=Path, required=True, help="PEFT adapter 目錄")
    parser.add_argument("--output", type=Path, required=True, help="輸出目錄")
    parser.add_argument(
        "--lora-alpha", type=float, default=None,
        help="覆寫 adapter 的 lora_alpha（有效縮放 = lora_alpha / r）；省略則沿用 adapter_config.json",
    )
    args = parser.parse_args()
    if args.lora_alpha is not None and args.lora_alpha <= 0:
        parser.error("--lora-alpha 必須大於 0")
    try:
        merge(args.base, args.adapter, args.output, args.lora_alpha)
    except Exception as exc:  # noqa: BLE001 - report to the task log
        print(f"合併失敗：{exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
