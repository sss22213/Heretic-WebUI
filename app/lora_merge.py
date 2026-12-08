# SPDX-License-Identifier: AGPL-3.0-or-later
"""Merge a PEFT LoRA adapter into a full model.

Runs as a subprocess (`python -u -m app.lora_merge`) so the heavy
torch/transformers/peft imports and the multi-GB weight load never happen
inside the web worker process.

Two ways to merge: loading the whole base model and letting PEFT merge it,
or, for base models too large for RAM, rewriting just the stored tensors the
adapter changes.

An adapter exported from Heretic's low-VRAM MoE mode comes with a second
file: the directions ablated from the fused routed experts, which a LoRA
cannot express. Those are written into the experts' stored tensors, which
only the second way does.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

# The share of available RAM a base model's weights may take for the merge to
# load the whole model; beyond it only patching the weight files can work.
LOAD_MERGE_RAM_FRACTION = 0.9
# How PEFT names the two factors of a LoRA update on a linear module.
LORA_KEY = re.compile(r"^base_model\.model\.(?P<module>.+)\.lora_(?P<side>[AB])\.weight$")
INDEX_FILE = "model.safetensors.index.json"
OTHER_WEIGHT_SUFFIXES = {".bin", ".pth", ".pt", ".gguf", ".onnx", ".h5", ".msgpack", ".ot"}
# Heretic's low-VRAM MoE mode writes this next to the adapter (see low_vram.py
# in patches/heretic/0005): for every ablated output projection of fused routed
# experts, `<tensor>.direction` (the ablated directions as orthonormal rows, or
# a single unit vector) and the scalar `<tensor>.weight`. A job that whitened
# its directions (patches/heretic/0010) adds `<tensor>.reader`: one row per
# direction, along which the size of that direction is read instead.
EXPERT_ABLATION_FILE = "expert_ablation.safetensors"
ABLATION_KEY = re.compile(r"^(?P<tensor>.+)\.(?P<part>direction|weight|reader)$")


class PatchUnsupported(Exception):
    """The adapter cannot be merged by rewriting weight files alone."""


def auxiliary_files(base: Path, output: Path) -> list[Path]:
    """Base-model files to copy alongside the merged weights, relative to the base.

    save_pretrained only writes config and weights; tokenizer, processor and
    chat template files must come from the base model. Weight shards and
    files already produced by save_pretrained are excluded. Subfolders come
    along (Qwen4 keeps the tokenizer files that llama.cpp converts from in
    tokenizer-compat/), without the weights in other formats some repos keep
    in one.
    """
    results = []
    for path in sorted(base.rglob("*")):
        relative = path.relative_to(base)
        if not path.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        if path.suffix == ".safetensors" or relative.name == INDEX_FILE:
            continue
        if len(relative.parts) > 1 and path.suffix in OTHER_WEIGHT_SUFFIXES:
            continue
        if (output / relative).exists():
            continue
        results.append(relative)
    return results


def copy_auxiliary_files(base: Path, output: Path) -> None:
    for relative in auxiliary_files(base, output):
        print(f"複製附屬檔案：{relative}", flush=True)
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base / relative, output / relative)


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


def read_safetensors_header(path: Path) -> dict:
    """Tensor names, shapes and dtypes of a Safetensors file, without its data."""
    with path.open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(size))
    header.pop("__metadata__", None)
    return header


def weight_files(base: Path) -> list[Path]:
    return sorted(path for path in base.glob("*.safetensors") if path.is_file())


def base_tensor_files(base: Path) -> dict[str, Path]:
    """Which weight file of the base model holds each tensor."""
    index = base / INDEX_FILE
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        return {name: base / filename for name, filename in weight_map.items()}
    return {
        name: path for path in weight_files(base) for name in read_safetensors_header(path)
    }


def plan_patches(
    adapter_shapes: dict[str, list[int]], tensor_files: dict[str, Path]
) -> dict[Path, dict[str, tuple[str, str]]]:
    """Map each weight file to the tensors in it that the adapter changes.

    Every entry is `tensor name -> (lora_A key, lora_B key)`. A LoRA update on
    a linear module is the only thing that can be applied to a stored tensor
    by name; anything else in the adapter needs the model to be loaded.
    """
    factors: dict[str, dict[str, str]] = {}
    for key in adapter_shapes:
        match = LORA_KEY.match(key)
        if match is None:
            raise PatchUnsupported(f"adapter 含有線性層 LoRA 以外的權重：{key}")
        factors.setdefault(match["module"], {})[match["side"]] = key
    plan: dict[Path, dict[str, tuple[str, str]]] = {}
    for module, sides in factors.items():
        if set(sides) != {"A", "B"}:
            raise PatchUnsupported(f"adapter 的 {module} 缺少 lora_A 或 lora_B")
        target = f"{module}.weight"
        path = tensor_files.get(target)
        if path is None:
            raise PatchUnsupported(f"基底模型的權重檔內找不到 {target}")
        rank, fan_in = adapter_shapes[sides["A"]]
        fan_out, rank_b = adapter_shapes[sides["B"]]
        if rank != rank_b:
            raise PatchUnsupported(f"adapter 的 {module} 兩個因子的 rank 不一致")
        if read_safetensors_header(path)[target]["shape"] != [fan_out, fan_in]:
            raise PatchUnsupported(f"{target} 的形狀與 adapter 不符")
        plan.setdefault(path, {})[target] = (sides["A"], sides["B"])
    return plan


def plan_expert_ablations(
    ablation_shapes: dict[str, list[int]], tensor_files: dict[str, Path]
) -> dict[Path, dict[str, str]]:
    """Map each weight file to the expert tensors in it that get a direction ablated.

    Every entry is `tensor name -> name the ablation is recorded under`. The
    ablation is recorded for the fused output projection of a layer's experts,
    (experts, output, input), which is how the model holds it and how Qwen's
    own checkpoints store it. A checkpoint saved by Transformers stores one
    (output, input) matrix per expert instead, and each of them gets the same
    directions. They live in the output space: one vector, or one per row.
    """
    parts: dict[str, set[str]] = {}
    for key in ablation_shapes:
        match = ABLATION_KEY.match(key)
        if match is None:
            raise PatchUnsupported(f"{EXPERT_ABLATION_FILE} 含有無法辨識的項目：{key}")
        parts.setdefault(match["tensor"], set()).add(match["part"])
    plan: dict[Path, dict[str, str]] = {}
    for target, found in parts.items():
        if found - {"reader"} != {"direction", "weight"}:
            raise PatchUnsupported(f"{EXPERT_ABLATION_FILE} 的 {target} 缺少 direction 或 weight")
        direction = ablation_shapes[f"{target}.direction"]
        if len(direction) not in (1, 2) or ablation_shapes[f"{target}.weight"] != []:
            raise PatchUnsupported(f"{EXPERT_ABLATION_FILE} 的 {target} 形狀不正確")
        # A reader goes with each direction, in the same space.
        if "reader" in found and ablation_shapes[f"{target}.reader"] != direction:
            raise PatchUnsupported(f"{EXPERT_ABLATION_FILE} 的 {target} 的 reader 與 direction 形狀不符")
        if target in tensor_files:
            stored = {target: 3}
        else:
            module, _, parameter = target.rpartition(".")
            per_expert = re.compile(
                re.escape(module) + r"\.\d+\." + re.escape(parameter) + r"\.weight$"
            )
            stored = {name: 2 for name in tensor_files if per_expert.match(name)}
        if not stored:
            raise PatchUnsupported(f"基底模型的權重檔內找不到 {target}")
        for name, dimensions in stored.items():
            path = tensor_files[name]
            shape = read_safetensors_header(path)[name]["shape"]
            if len(shape) != dimensions or shape[-2] != direction[-1]:
                raise PatchUnsupported(f"{name} 的形狀與 routed experts 的消融方向不符")
            plan.setdefault(path, {})[name] = target
    return plan


def ablate_experts(weight, direction, strength: float, reader=None):
    """W - strength * V^T V W for the output projection W of one expert or of a stack of them.

    The rows of V are the ablated directions, which are orthonormal. A single
    direction may also come as a plain vector, as adapters exported before
    there could be several store it. With a reader R, one row per direction,
    the size of each direction is read along its row: W - strength * V^T R W.
    """
    import torch

    wide = weight.float()
    basis = direction.float().reshape(-1, direction.shape[-1])
    readers = basis if reader is None else reader.float().reshape(basis.shape)
    # How much of each direction every expert writes per input.
    along = torch.einsum("ko,...oi->...ki", readers, wide)
    return (wide - strength * torch.einsum("ko,...ki->...oi", basis, along)).to(weight.dtype)


def strength_factor(adapter: Path, lora_alpha: float | None) -> float:
    """How much weaker or stronger than exported an overridden lora_alpha makes the edit.

    The override scales the LoRA update linearly; the expert ablation is part of
    the same edit and follows it.
    """
    if lora_alpha is None:
        return 1.0
    stored = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))["lora_alpha"]
    return lora_alpha / stored


def check_patchable(config) -> None:
    """Refuse adapter features whose merge is more than W + scaling * B @ A."""
    reasons = {
        "DoRA": getattr(config, "use_dora", False),
        "fan_in_fan_out": getattr(config, "fan_in_fan_out", False),
        "lora_bias": getattr(config, "lora_bias", False),
        "modules_to_save": getattr(config, "modules_to_save", None),
        "alpha_pattern": getattr(config, "alpha_pattern", None),
        "layer_replication": getattr(config, "layer_replication", None),
    }
    used = [name for name, value in reasons.items() if value]
    if used:
        raise PatchUnsupported(f"adapter 使用了 {'、'.join(used)}，無法直接改寫權重檔")


def patch_merge(base: Path, adapter: Path, output: Path, lora_alpha: float | None = None) -> None:
    """Merge by rewriting only the stored tensors the adapter changes.

    The model is never built, so memory stays at one weight file, and every
    other tensor (including ones Transformers would drop or re-lay-out when
    saving, such as Qwen4's MTP head and fused experts) is copied untouched.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    config = adapter_config(adapter, lora_alpha)
    check_patchable(config)
    adapter_file = adapter / "adapter_model.safetensors"
    shapes = {name: entry["shape"] for name, entry in read_safetensors_header(adapter_file).items()}
    tensor_files = base_tensor_files(base)
    plan = plan_patches(shapes, tensor_files)
    factors = load_file(adapter_file)
    ablation_file = adapter / EXPERT_ABLATION_FILE
    ablations = load_file(ablation_file) if ablation_file.is_file() else {}
    ablation_plan = plan_expert_ablations(
        {name: list(tensor.shape) for name, tensor in ablations.items()}, tensor_files
    )
    factor = strength_factor(adapter, lora_alpha)
    files = weight_files(base)
    changed = sum(len(targets) for targets in plan.values())
    ablated = sum(len(targets) for targets in ablation_plan.values())
    print(
        f"直接改寫權重檔：{changed} 個線性層張量"
        + (f"與 {ablated} 個 routed experts 張量" if ablated else "")
        + f"分佈在 {len(plan.keys() | ablation_plan.keys())} / {len(files)} 個檔案，其餘原樣複製",
        flush=True,
    )
    output.mkdir(parents=True, exist_ok=True)
    for path in files:
        targets = plan.get(path, {})
        expert_targets = ablation_plan.get(path, {})
        if not targets and not expert_targets:
            print(f"複製：{path.name}", flush=True)
            shutil.copy2(path, output / path.name)
            continue
        print(f"改寫：{path.name}（{len(targets) + len(expert_targets)} 個張量）", flush=True)
        with safe_open(path, framework="pt") as file:
            metadata = file.metadata()
        tensors = load_file(path)
        for name, (a_key, b_key) in targets.items():
            weight = tensors[name]
            a, b = factors[a_key].float(), factors[b_key].float()
            # The rank comes from the factors, which is what a rank_pattern changes.
            scaling = lora_scaling(a.shape[0], config.lora_alpha, config.use_rslora)
            # Summed in float32 and rounded once, like a merge on the loaded model
            # would if it did not accumulate in the weights' own precision.
            tensors[name] = (weight.float() + scaling * (b @ a)).to(weight.dtype)
        for name, target in expert_targets.items():
            tensors[name] = ablate_experts(
                tensors[name],
                ablations[f"{target}.direction"],
                factor * ablations[f"{target}.weight"].item(),
                ablations.get(f"{target}.reader"),
            )
        save_file(tensors, output / path.name, metadata=metadata)
        del tensors
    index = base / INDEX_FILE
    if index.is_file():
        shutil.copy2(index, output / INDEX_FILE)
    copy_auxiliary_files(base, output)
    print("合併完成", flush=True)


def available_memory() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def choose_strategy(base: Path, adapter: Path) -> str:
    """Load the model when its weights fit in RAM, patch the files when not.

    An adapter that comes with an expert ablation is always patched in: its
    model stores tensors that loading and saving again would drop or re-lay out.
    """
    if (adapter / EXPERT_ABLATION_FILE).is_file():
        print(f"adapter 附有 {EXPERT_ABLATION_FILE}，以直接改寫權重檔的方式合併", flush=True)
        return "patch"
    weights = sum(path.stat().st_size for path in weight_files(base))
    available = available_memory()
    if available is not None and weights > available * LOAD_MERGE_RAM_FRACTION:
        print(
            f"基底模型權重 {weights / 1024**3:.1f} GiB，超過可用 RAM {available / 1024**3:.1f} GiB "
            "能載入的範圍，改用直接改寫權重檔的方式合併",
            flush=True,
        )
        return "patch"
    return "load"


def merge(
    base: Path,
    adapter: Path,
    output: Path,
    lora_alpha: float | None = None,
    strategy: str = "auto",
) -> None:
    if strategy == "auto":
        strategy = choose_strategy(base, adapter)
    if strategy == "patch":
        patch_merge(base, adapter, output, lora_alpha)
    else:
        load_merge(base, adapter, output, lora_alpha)


def load_merge(base: Path, adapter: Path, output: Path, lora_alpha: float | None = None) -> None:
    if (adapter / EXPERT_ABLATION_FILE).is_file():
        raise RuntimeError(
            f"adapter 附有 {EXPERT_ABLATION_FILE}（routed experts 的消融），"
            "只能用直接改寫權重檔的方式合併（--strategy patch）"
        )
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
    copy_auxiliary_files(base, output)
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
    parser.add_argument(
        "--strategy", choices=("auto", "load", "patch"), default="auto",
        help="load：載入整個模型後合併；patch：只改寫受影響的權重檔張量；auto：依可用 RAM 決定",
    )
    args = parser.parse_args()
    if args.lora_alpha is not None and args.lora_alpha <= 0:
        parser.error("--lora-alpha 必須大於 0")
    # The default goes unsaid so the merge decides for itself.
    options = {} if args.strategy == "auto" else {"strategy": args.strategy}
    try:
        merge(args.base, args.adapter, args.output, args.lora_alpha, **options)
    except Exception as exc:  # noqa: BLE001 - report to the task log
        print(f"合併失敗：{exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
