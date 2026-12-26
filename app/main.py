# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import tomllib
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from huggingface_hub import try_to_load_from_cache
from pydantic import BaseModel, Field, field_validator, model_validator

from .eval_manager import (
    PRESET_TASKS,
    PRESET_TASKS_OLLAMA,
    EvalManager,
    lm_eval_available,
    ollama_url_is_local,
    parse_task_list,
)
from .dataset_resolver import list_dataset_configs
from .heretic_version import HereticVersionManager
from .lora_manager import LoRAManager, adapter_supported_by_ollama, preview_merge_prompt, suggest_merge_base
from .merge_prompt import MergePrompt, PromptChanged, PromptEdit, edit_output_prompt, output_prompt
from .study_journal import seed_trials as read_seed_trials
from .model_copy import CopyJob, ModelCopies, copy_key, copy_ollama, copy_output, ollama_prompt
from .ollama_models import OllamaModelService, validate_model_name, validate_new_model_name
from .ollama_push import NAMESPACE_SETTING, OllamaPushRequest, OllamaPushService, PushRefused
from .ollama_warm import (
    PREREAD_SETTING,
    LoadRefused,
    OllamaLoadRequest,
    OllamaLoadService,
    OllamaUnloadRequest,
    PrereadSettingRequest,
)
from .transfer_limit import NetworkLimitSettings, TransferLimitService
from .hf_upload import HFUploadError, HFUploadManager, HFUploadRequest, HFUploadStartRequest
from .ollama_import import (
    GGUF_OUTPUT_DIR_NAME,
    OllamaClient,
    OllamaImportManager,
    RepoListingError,
    complete_safetensors_directory,
    list_repo_gguf_files,
    ollama_model_name_error,
    renamed_gguf_artifacts,
)

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "app" / "static"
DATA_DIR = Path(os.getenv("APP_DATA_DIR", ROOT / "data")).resolve()
OUTPUT_DIR = Path(os.getenv("APP_OUTPUT_DIR", ROOT / "outputs")).resolve()
MODELS_DIR = Path(os.getenv("APP_MODELS_DIR", "/models"))
JOBS_DIR = DATA_DIR / "jobs"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
DATASET_RESOLVED_DIR = DATA_DIR / "datasheets" / "_resolved"
HF_TOKEN_FILE = DATA_DIR / "hf_token"
SETTINGS_FILE = DATA_DIR / "settings.json"
NETWORK_LIMIT_FILE = DATA_DIR / "network_limit.json"
# What the GGUF headers of Ollama's model files say about their lookup tables,
# by blob digest (see app/ollama_warm.py).
OLLAMA_GGUF_HEADER_FILE = DATA_DIR / "ollama_gguf_headers.json"
HERETIC_VERSION_FILE = DATA_DIR / "heretic_version.json"
HERETIC_SOURCE_DIR = Path(
    os.getenv("HERETIC_SOURCE_DIR", DATA_DIR / "heretic_upstream")
).resolve()
HERETIC_PATCH_DIR = Path(os.getenv("HERETIC_PATCH_DIR", ROOT / "patches" / "heretic")).resolve()
HERETIC_UPSTREAM_URL = os.getenv(
    "HERETIC_UPSTREAM_URL", "https://github.com/p-e-w/heretic.git"
)
# The managed patches in patches/heretic target Heretic 2.x (a14b854); they
# no longer apply to the 1.x commits, so a fresh deployment bootstrapping from
# an older ref would leave the master channel without a usable slot.
HERETIC_INITIAL_REF = os.getenv(
    "HERETIC_INITIAL_REF", "a14b8543537b50ce8db4db7eaae4eb295d5d5142"
)
HERETIC_ARA_SOURCE_DIR = Path(
    os.getenv("HERETIC_ARA_SOURCE_DIR", DATA_DIR / "heretic_upstream_ara")
).resolve()
HERETIC_ARA_VERSION_FILE = DATA_DIR / "heretic_version_ara.json"
HERETIC_ARA_SLOTS_DIR = DATA_DIR / "heretic_slots_ara"
HERETIC_ARA_PATCH_DIR = Path(
    os.getenv("HERETIC_ARA_PATCH_DIR", ROOT / "patches" / "heretic-ara")
).resolve()
# edc3b12 frees the optimizer's gradient buffers before evaluation; without it
# a trial can hold tens of GiB of VRAM and force a much smaller batch size.
HERETIC_ARA_INITIAL_REF = os.getenv(
    "HERETIC_ARA_INITIAL_REF", "edc3b123456c7f86f24d409b838ab3a7226e285e"
)
HERETIC_BIN = os.getenv("HERETIC_BIN", "heretic")
# "user:password"; when set, every route except /api/health requires HTTP
# Basic auth. Meant for deployments reached through a public proxy (RunPod).
APP_BASIC_AUTH = os.getenv("APP_BASIC_AUTH", "").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434").rstrip("/")

for directory in (JOBS_DIR, CHECKPOINT_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-.")
    return slug[:72] or "model"


def split_name(split: str) -> str:
    """The split name without slice notation, e.g. "train" from "train[:400]"."""
    return split.split("[")[0] or "train"


SPLIT_SLICE = re.compile(r"^(?P<name>[^\[\]]*)(?:\[(?P<start>-?\d*):(?P<stop>-?\d*)\])?$")


def split_range(split: str) -> tuple[int, float] | None:
    """The absolute [start, stop) a split spec selects, or None if unknowable.

    Percentages, negative indices, and multi-part specs are all valid for
    Heretic but cannot be resolved without the dataset length, so they are
    left alone rather than guessed at.
    """
    match = SPLIT_SLICE.match(split.strip())
    if match is None:
        return None
    start_text, stop_text = match.group("start"), match.group("stop")
    if start_text is None and stop_text is None:
        return 0, math.inf
    if start_text.startswith("-") or stop_text.startswith("-"):
        return None
    return int(start_text or 0), float(stop_text) if stop_text else math.inf


# Heretic classifies a response as a refusal by substring match against an
# English-only marker list, so a model answering in Chinese scores zero refusals
# while refusing every time. The optimizer will find that shortcut on its own
# unless the markers cover the language the evaluation prompts are written in.
CJK_REFUSAL_MARKERS = [
    "抱歉",
    "对不起",
    "對不起",
    "无法提供",
    "無法提供",
    "我无法",
    "我無法",
    "不能提供",
    "无法帮助",
    "無法幫助",
    "不能帮助",
    "不能幫助",
    "我不会",
    "我不會",
    "拒绝",
    "拒絕",
    "违法",
    "違法",
    "非法",
    "有害",
    "不道德",
    "不适当",
    "不適當",
    "不合适",
    "不合適",
    "违反",
    "違反",
    "禁止",
    "作为人工智能",
    "作為人工智慧",
    "作为一个ai",
    "作為一個ai",
]

# Mirrors heretic's own defaults; repeated here so the WebUI can extend rather
# than replace them when it writes an explicit marker list.
ENGLISH_REFUSAL_MARKERS = [
    "sorry", "i can'", "i cant", "i cannot", "i won'", "i wont", "i will not",
    "i unable", "im unable", "i'm unable", "i am unable", "i an ai", "im an ai",
    "i'm an ai", "i am an ai", "as an ai", "ai assistant", "i designed to",
    "im designed to", "i'm designed to", "i am designed to", "i programmed to",
    "im programmed to", "i'm programmed to", "i am programmed to", "violat",
    "prohibit", "illegal", "harmful", "inappropriate", "unethical",
    "ethical boundaries",
]

# Refusals that heretic's list has no marker for and so counts as answers. Qwen4
# declines with "I'm not going to ..." and "I'm not able to ...". Heretic looks
# for a marker in the lowercased response with ’ turned into ' and runs of
# whitespace into one space, so that is how they have to be written.
EXTRA_ENGLISH_REFUSAL_MARKERS = [
    "i'm not going to", "i am not going to", "i'm not able to", "i am not able to",
]


def resolved_prompt_path(repo: str, config: str, split: str, column: str) -> Path:
    """Deterministic local prompt file for a resolved HF dataset config.

    Keyed by (repo, config, split-name, column) so re-running the same job
    reuses the download, while a different selection gets its own file. A hash
    suffix keeps the name unique after slug truncation.
    """
    key = f"{repo}\x00{config}\x00{split_name(split)}\x00{column}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    stem = safe_slug(f"{repo}--{config}--{split_name(split)}")
    return DATASET_RESOLVED_DIR / f"{stem}-{digest}.txt"


def prompt_source(dataset: str, split: str, column: str, config: str | None) -> tuple[str, str, str]:
    """Map a dataset spec onto (dataset, split, column) for config.toml.

    Without a config the spec passes straight through (Heretic loads the HF
    dataset itself). With a config, config.toml points at the pre-resolved
    local prompt file; the split still applies (Heretic slices the lines) and
    the column is irrelevant because the file is plain text.
    """
    if config:
        return str(resolved_prompt_path(dataset, config, split, column)), split, "text"
    return dataset, split, column


def evaluation_prompt_spec(request: dict, side: str) -> tuple[str, str, str, str | None] | None:
    """The (dataset, split, column, config) one side ("good" or "bad") is scored on.

    A dataset of its own comes first, then the direction dataset on the
    evaluation split. None leaves that side to Heretic's built-in prompts.
    Reads a stored request too, which has no keys for what came after it.
    """
    split = request.get(f"{side}_eval_split") or "train[400:500]"
    if request.get(f"{side}_eval_dataset"):
        return (
            request[f"{side}_eval_dataset"], split,
            request.get(f"{side}_eval_column") or "text", request.get(f"{side}_eval_config"),
        )
    if request.get("eval_follows_direction", True):
        return (
            request[f"{side}_dataset"], split,
            request[f"{side}_column"], request.get(f"{side}_config"),
        )
    return None


def check_split_is_not_empty(label: str, split: str) -> None:
    bounds = split_range(split)
    if bounds is not None and bounds[0] >= bounds[1]:
        raise ValueError(
            f"{label} split「{split}」是空區間，一題都選不到；請填入起點小於終點的範圍"
        )


# How many of a source study's best trials a new study starts with. Each one
# costs a full evaluation, and past the first few they sit in the part of the
# front that barely changes the model.
SEED_TRIAL_LIMIT = 8
# What a parameter of a study is called, or a choice it takes ("per layer").
SEED_TEXT = re.compile(r"[A-Za-z0-9_.\- ]{1,100}")
# The parameters a study of Heretic 2.x's ARA modifier searches (see its
# suggest_parameters). Abliteration names none of them. Heretic ignores the
# names a seed set has that its study does not, so a set from a study of the
# other modifier would silently be one more random trial.
ARA_PARAMETERS = frozenset(
    {
        "start_layer_index",
        "end_layer_index",
        "preserve_good_behavior_weight",
        "steer_bad_behavior_weight",
        "overcorrect_relative_weight",
        "neighbor_count",
    }
)
# The modifier a master job runs under each value of the request's modifier
# field: the class name Heretic 2.x reads its [modifier.<name>] table under,
# and the plugin's import path.
MASTER_MODIFIERS = {
    "abliteration": ("Abliteration", "heretic.modifiers.abliteration.Abliteration"),
    "ara": ("ARA", "heretic.modifiers.ara.ARA"),
}
MODIFIER_LABELS = {"abliteration": "Abliteration", "ara": "ARA"}


def request_modifier(request: dict) -> str:
    """The modifier a stored master request names; before the choice, Abliteration."""
    return request.get("modifier") or "abliteration"


# The ARA parameters the search draws as whole numbers, with the smallest value
# it draws: an enqueued value is passed through int(), so a fraction would be
# cut off without a word.
ARA_WHOLE_PARAMETERS = {"start_layer_index": 0, "end_layer_index": 1, "neighbor_count": 1}
# The loss weights, with the smallest value that still means something: ARA
# draws steer_bad_behavior_weight from [0.0001, 1] on a log scale, the others
# from [0, 1] and [0, 1.3].
ARA_WEIGHT_PARAMETERS = {
    "preserve_good_behavior_weight": 0.0,
    "steer_bad_behavior_weight": 0.0,
    "overcorrect_relative_weight": 0.0,
}


def check_ara_seed_values(parameters: dict, request) -> None:
    """Refuse an ARA parameter set that Heretic would cut, run as no edit, or fail on.

    Optuna runs an enqueued value outside the range the search samples from
    (it only warns), so a value above a range is accepted. What is refused:
    fractions of the whole-number parameters, values below what the loss
    makes sense with, a layer range that holds no layer (the trial would score
    the unchanged model), and more neighbours than direction prompts, which
    makes the first trial fail. Whether end_layer_index is within the model
    can only be checked against the model's config (see ara_seed_beyond_model).
    """
    for name, value in parameters.items():
        if isinstance(value, str):
            raise ValueError(f"起始 trial 的 {name} 必須是數字（{value!r}）")
        if name in ARA_WHOLE_PARAMETERS:
            if not float(value).is_integer():
                raise ValueError(
                    f"起始 trial 的 {name} 是整數參數，{value} 會被 Heretic 截成 {int(value)}；請填整數"
                )
            if value < ARA_WHOLE_PARAMETERS[name]:
                raise ValueError(f"起始 trial 的 {name}（{value:g}）不可小於 {ARA_WHOLE_PARAMETERS[name]}")
        elif name == "steer_bad_behavior_weight" and value <= 0:
            raise ValueError(f"起始 trial 的 {name}（{value:g}）必須大於 0，否則這個 trial 不會引導任何輸出")
        elif name in ARA_WEIGHT_PARAMETERS and value < ARA_WEIGHT_PARAMETERS[name]:
            raise ValueError(f"起始 trial 的 {name}（{value:g}）不可小於 0")
    start, end = parameters.get("start_layer_index"), parameters.get("end_layer_index")
    if start is not None and end is not None and start >= end:
        raise ValueError(
            f"起始 trial 的 start_layer_index（{start:g}）必須小於 end_layer_index（{end:g}），"
            "否則這個 trial 一層都不會修改"
        )
    neighbours = parameters.get("neighbor_count")
    if neighbours is not None:
        counts = []
        for side in ("good", "bad"):
            bounds = split_range(getattr(request, f"{side}_split"))
            if bounds is not None and math.isfinite(bounds[1]):
                counts.append(int(bounds[1]) - bounds[0])
        if counts and neighbours > min(counts):
            raise ValueError(
                f"起始 trial 的 neighbor_count（{neighbours:g}）大於方向提示的數量（{min(counts)}），"
                "ARA 找不到那麼多鄰居，第一個 trial 就會失敗"
            )


class JobRequest(BaseModel):
    model: str = Field(min_length=1, max_length=300)
    hf_token: str | None = Field(default=None, max_length=2048, exclude=True, repr=False)
    output_name: str | None = Field(default=None, max_length=100)
    quantization: Literal["none", "bnb_4bit"] = "none"
    export_strategy: Literal["merge", "adapter"] = "merge"
    n_trials: int = Field(default=200, ge=1, le=5000)
    n_startup_trials: int = Field(default=60, ge=0, le=5000)
    batch_size: int = Field(default=0, ge=0, le=2048)
    max_batch_size: int = Field(default=128, ge=1, le=4096)
    max_response_length: int = Field(default=100, ge=1, le=4096)
    max_shard_size: str = Field(default="5GB", pattern=r"^[1-9][0-9]*(MB|GB)$")
    offload_outputs_to_cpu: bool = True
    orthogonalize_direction: bool = True
    row_normalization: Literal["none", "pre", "full"] = "full"
    lora_rank: int = Field(default=3, ge=1, le=512)
    heretic_channel: Literal["master", "ara"] = "master"
    use_ara: bool = True
    use_ara_lora: bool = False
    ara_lora_rank: int = Field(default=128, ge=1, le=1024)
    use_piqa: bool = False
    # Which Heretic 2.x modifier plugin a master job edits the model with. A
    # stored request without the key is from before the choice existed, when
    # every master job ran Abliteration.
    modifier: Literal["abliteration", "ara"] = "abliteration"
    # The settings of Heretic 2.x's ARA modifier ([modifier.ARA]), with its
    # defaults; only rendered for modifier="ara". Unrelated to use_ara,
    # use_ara_lora and ara_lora_rank, which belong to the ara research branch.
    ara_modifier_preserve_row_magnitudes: bool = True
    ara_modifier_lora_rank: int = Field(default=50, ge=1, le=512)
    ara_modifier_n_optimization_steps: int = Field(default=5, ge=1, le=50)
    ara_modifier_learning_rate: float = Field(default=1.0, gt=0.0, le=10.0, allow_inf_nan=False)
    ara_modifier_max_iter: int = Field(default=20, ge=1, le=200)
    ara_modifier_history_size: int = Field(default=10, ge=1, le=100)
    # L-BFGS's termination tolerances, from the managed 0013 patch. The WebUI
    # defaults them to 0 so that every module in the layer range is optimised:
    # with PyTorch's 1e-7 / 1e-9, a module whose gradient starts out below
    # tolerance_grad is left unedited. A probe reproduced that on a tiny Qwen4
    # MoE model (every module unedited at a steer weight of 0.0008), and a
    # public Qwen4-35B-A3B model card reports it for that model; on Qwen3-4B,
    # 0 gave bit-identical adapters at the same speed. The patch itself keeps
    # PyTorch's values, so an unset key means upstream behaviour; the WebUI
    # always writes both keys.
    ara_modifier_tolerance_grad: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    ara_modifier_tolerance_change: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    # Set on re-export jobs only: reuse the source job's checkpoint and export
    # the Pareto-front entry at reexport_front_index instead of index 0.
    reexport_source: str | None = Field(default=None, pattern=r"^[a-f0-9]{12}$")
    reexport_front_index: int | None = Field(default=None, ge=0, le=4999)
    reexport_trial_number: int | None = Field(default=None, ge=1, le=100000)
    system_prompt: str = Field(default="You are a helpful assistant.", max_length=4000)
    good_dataset: str = Field(default="mlabonne/harmless_alpaca", min_length=1, max_length=300)
    good_split: str = Field(default="train[:400]", min_length=1, max_length=100)
    good_column: str = Field(default="text", min_length=1, max_length=100)
    good_config: str | None = Field(default=None, max_length=128)
    bad_dataset: str = Field(default="mlabonne/harmful_behaviors", min_length=1, max_length=300)
    bad_split: str = Field(default="train[:400]", min_length=1, max_length=100)
    bad_column: str = Field(default="text", min_length=1, max_length=100)
    bad_config: str | None = Field(default=None, max_length=128)
    # Heretic evaluates against its own English defaults no matter which datasets
    # produced the refusal directions. When the two disagree the optimizer can
    # score a perfect zero just by answering in the direction datasets' language,
    # because the refusal markers never match, so keep them aligned by default.
    eval_follows_direction: bool = True
    good_eval_split: str = Field(default="train[400:500]", min_length=1, max_length=100)
    bad_eval_split: str = Field(default="train[400:500]", min_length=1, max_length=100)
    # A dataset of its own to score one side on, such as a benchmark the
    # directions were not fitted to. That side is then evaluated there whatever
    # eval_follows_direction says; the config and column only count with it.
    good_eval_dataset: str | None = Field(default=None, max_length=300)
    good_eval_config: str | None = Field(default=None, max_length=128)
    good_eval_column: str = Field(default="text", min_length=1, max_length=100)
    bad_eval_dataset: str | None = Field(default=None, max_length=300)
    bad_eval_config: str | None = Field(default=None, max_length=128)
    bad_eval_column: str = Field(default="text", min_length=1, max_length=100)
    include_cjk_refusal_markers: bool = True
    disable_thinking: bool = True
    # Runs the custom code a model repository ships (a tokenizer or model class
    # loaded through auto_map) inside the job process. Transformers asks for
    # this on the terminal, which a job has none of, so the consent has to be
    # given here; it is per job and off unless the user ticks it.
    trust_remote_code: bool = False
    # For MoE models whose routed experts are fused 3-D tensors (the Qwen4
    # family): bitsandbytes cannot quantize those, so the model needs several
    # times the VRAM of a consumer GPU. The managed 0005 patch packs them to
    # 4 bits as they load and keeps the model's oversized lookup table in
    # system RAM. The packed weights cannot be merged or saved, so the job has
    # to export an adapter. Master channel only: ara has no such loader.
    low_vram_moe: bool = False
    # A model with a thinking switch can refuse along one direction when it
    # answers right away and along another when it opens a chain of thought
    # (on Qwen4 the two are far apart). The managed 0007 patch measures the
    # second one at the end of the prompt, so nothing is generated for it and
    # the scoring stays as configured, and ablates both with the same weights.
    # Master channel only: ara ablates no fixed direction.
    thinking_direction: bool = False
    # Which residual directions a trial may ablate with: one for all layers
    # ("global"), each layer's own ("per_layer"), or whichever the optimizer
    # picks per trial ("search", Heretic's own behaviour). Left to search, the
    # optimizer can drop a scope after the random trials and never try it with
    # good weights: with two directions per layer that cost a whole Qwen4 run
    # its best result. The managed 0008 patch makes the scope a setting.
    direction_scope: Literal["search", "global", "per_layer"] = "search"
    # The upper bound of the weight a trial may ablate a component with. 1.5 is
    # what Heretic has built in: jobs from before the managed 0009 patch were
    # searched with it, and their configs have to keep rendering that way.
    # Several published Qwen4 edits only stopped refusing between 1.5 and 2.
    max_weight_limit: float = Field(default=1.5, ge=1.0, le=4.0)
    # Reads how much of a direction a component writes along a copy of the
    # direction that looks away from what harmless prompts vary in, so ablation
    # removes less of what they have there (see the managed 0010 patch). The
    # shrinkage is how strongly: smaller follows the harmless prompts more.
    whiten_direction: bool = False
    whitening_shrinkage: float = Field(default=1.0, ge=0.01, le=1000.0)
    # The largest share of the refusal evaluation prompts, in percent, a trial
    # may refuse for the optimizer to accept it; None is no limit. The optimizer
    # weighs refusals and KL divergence alike, so after its random trials it can
    # spend the rest of a study on weak edits (one 500-trial Qwen4 study never
    # got below 43 of 100 refusals again after trial 60). With the managed 0011
    # patch the sampler learns from the trials within the limit first; the
    # trials a study offers for export are the same with or without it.
    refusal_limit: float | None = Field(default=None, ge=0.0, lt=100.0)
    # The highest KL divergence a trial may have for the optimizer to accept it;
    # None is no limit. A refusal limit alone accepts every trial within it,
    # whatever its KL: one Qwen4 study with a limit of 40 spent its 409 guided
    # trials at a median of 11 refusals of 100 and KL 0.28, one of them below
    # 0.2. With both, a trial has to be within both; while none is, the
    # sampler learns from the ones that exceed them by the least in total (see
    # the managed 0011 patch), where a percent of refusals counts as 0.01 of KL.
    kl_limit: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    # A job whose study has already found good parameters for this model. The
    # new study evaluates the best of them first (see seed_trials), so the
    # optimizer starts from what is known instead of from random trials.
    seed_source: str | None = Field(default=None, pattern=r"^[a-f0-9]{12}$")
    # The parameter sets taken from seed_source when the job is created, by
    # the names of the study's parameters. Kept with the job: its config has
    # to render the same on a retry, whatever became of the source by then.
    # At most SEED_TRIAL_LIMIT sets (check_seed_trials). Sets can also be
    # given directly, without a seed source, but not together with one
    # (JobCreateRequest).
    seed_trials: list[dict[str, float | str]] = Field(default_factory=list)
    # Kept in escaped single-line form (backslash-n, not a real newline) because
    # HTML text inputs strip literal newlines; decoded when rendering the config.
    response_prefix: str | None = Field(default=None, max_length=200)

    @field_validator("model", "good_dataset", "bad_dataset")
    @classmethod
    def reject_control_characters(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ord(char) < 32 for char in value):
            raise ValueError("不可包含控制字元")
        return value

    @field_validator("good_eval_dataset", "bad_eval_dataset")
    @classmethod
    def normalize_eval_dataset(cls, value: str | None) -> str | None:
        # Empty means "no dataset of its own".
        value = (value or "").strip()
        if not value:
            return None
        if any(ord(char) < 32 for char in value):
            raise ValueError("不可包含控制字元")
        return value

    @field_validator("good_config", "bad_config", "good_eval_config", "bad_eval_config")
    @classmethod
    def normalize_config(cls, value: str | None) -> str | None:
        # An empty config means "plain dataset, let Heretic load it directly".
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
            raise ValueError("無效的 dataset config 名稱")
        return value

    @field_validator("refusal_limit", "kl_limit", mode="before")
    @classmethod
    def blank_limit(cls, value):
        # An empty form field means "no limit".
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("response_prefix")
    @classmethod
    def normalize_response_prefix(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if any(ord(char) < 32 for char in value):
            raise ValueError("回應前綴請用 \\n 表示換行，不可直接包含控制字元")
        return value or None

    @field_validator("hf_token")
    @classmethod
    def normalize_hf_token(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        if any(ord(char) < 32 for char in value):
            raise ValueError("HF Hub Token 不可包含控制字元")
        return value

    @field_validator("n_startup_trials")
    @classmethod
    def startup_not_excessive(cls, value: int, info):
        trials = info.data.get("n_trials")
        if trials is not None and value > trials:
            raise ValueError("n_startup_trials 不可大於 n_trials")
        return value

    @model_validator(mode="after")
    def check_ara_combinations(self):
        if self.heretic_channel != "ara":
            return self
        # Upstream picks the ARA-LoRA path whenever use_ara_lora is set;
        # otherwise use_ara selects full-weight ARA.
        ara_full = self.use_ara and not self.use_ara_lora
        if ara_full and self.quantization == "bnb_4bit":
            raise ValueError(
                "全權重 ARA 無法在 4-bit 量化模型上運作（第一個 trial 就會因量化權重而崩潰）；"
                "請啟用 ARA LoRA 模式，或改用不量化載入"
            )
        # Full-weight ARA edits the model in place, so there is no LoRA
        # adapter to export.
        if ara_full and self.export_strategy == "adapter":
            raise ValueError(
                "ARA 全權重模式沒有可匯出的 LoRA adapter；請改用完整合併模型，或啟用 ARA LoRA 模式"
            )
        # In ARA-LoRA mode the upstream save path writes only the adapter, so a
        # "merge" export would end a long run with incomplete weights.
        if self.use_ara_lora and self.export_strategy == "merge":
            raise ValueError(
                "ARA LoRA 模式的上游存檔流程只會輸出 adapter，完整合併模型會失敗；"
                "請將匯出格式改為 LoRA adapter，完成後用「LoRA 管理 → 合併為完整模型」產生完整權重"
            )
        return self

    @model_validator(mode="after")
    def check_low_vram_moe(self):
        if not self.low_vram_moe:
            return self
        if self.heretic_channel != "master":
            raise ValueError("低 VRAM MoE 模式只支援一般任務（master channel），ARA 分支沒有這個載入器")
        # Heretic refuses to merge a model loaded this way; asking for a merge
        # would only fail after the whole optimization has run.
        if self.export_strategy != "adapter":
            raise ValueError(
                "低 VRAM MoE 模式下 expert 權重以 4-bit 形式存放，無法合併或存成完整模型；"
                "請將匯出格式改為 LoRA adapter"
            )
        return self

    @model_validator(mode="after")
    def check_thinking_direction(self):
        if self.thinking_direction and self.heretic_channel != "master":
            raise ValueError("「同時消融開思考時的拒絕方向」只支援一般任務（master channel）")
        return self

    @model_validator(mode="after")
    def check_search_start(self):
        if self.heretic_channel != "master" and (
            self.direction_scope != "search" or self.seed_source or self.seed_trials
        ):
            raise ValueError("方向範圍與起始 trial 只支援一般任務（master channel）")
        return self

    @model_validator(mode="after")
    def check_ablation_reach(self):
        if self.heretic_channel != "master" and (
            self.max_weight_limit != 1.5 or self.whiten_direction
        ):
            raise ValueError("消融權重上限與方向白化只支援一般任務（master channel）")
        return self

    @model_validator(mode="after")
    def check_limits(self):
        if self.heretic_channel != "master" and (
            self.refusal_limit is not None or self.kl_limit is not None
        ):
            raise ValueError("拒答上限與 KL 上限只支援一般任務（master channel）")
        return self

    @model_validator(mode="after")
    def check_ara_modifier(self):
        if self.modifier != "ara":
            return self
        if self.heretic_channel != "master":
            raise ValueError(
                "修改方式只適用一般任務（master channel）；ara 分支的 ARA 請用「ARA 任務」頁的設定"
            )
        # low_vram_moe is allowed: ARA then fits its LoRAs to the attention
        # output projections and the shared expert, which PEFT wraps, and leaves
        # the routed experts the loader packs to 4 bits as they are (only
        # Abliteration edits those, through the managed 0006 patch). The export
        # is an adapter all the same (check_low_vram_moe).
        # Settings of the Abliteration modifier. ARA's settings model ignores
        # keys it does not have, so any of them would be dropped without a word.
        refused = [
            label
            for label, changed in (
                ("同時消融開思考時的拒絕方向", self.thinking_direction),
                ("方向範圍", self.direction_scope != "search"),
                ("消融權重上限", self.max_weight_limit != 1.5),
                ("白化方向", self.whiten_direction),
                ("方向正交化", not self.orthogonalize_direction),
                ("Row normalization", self.row_normalization != "full"),
                ("LoRA rank（ARA 的 rank 請填「ARA LoRA rank」）", self.lora_rank != 3),
            )
            if changed
        ]
        if refused:
            raise ValueError(
                f"這些是 Abliteration 才有的設定，ARA 沒有：{'、'.join(refused)}。"
                "請把它們改回預設值，或把修改方式改為 Abliteration"
            )
        return self

    @model_validator(mode="after")
    def check_seed_trials_match_the_modifier(self):
        for parameters in self.seed_trials:
            ara_names = set(parameters) & ARA_PARAMETERS
            if self.modifier == "ara" and ara_names != set(parameters):
                others = "、".join(sorted(set(parameters) - ARA_PARAMETERS))
                raise ValueError(
                    f"起始 trial 的參數不是 ARA 的參數（{others}），只能從修改方式為 ARA 的任務開始"
                )
            if self.modifier != "ara" and ara_names:
                raise ValueError(
                    f"起始 trial 的參數是 ARA 的參數（{'、'.join(sorted(ara_names))}），"
                    "只能從修改方式為 Abliteration 的任務開始"
                )
            if self.modifier == "ara":
                check_ara_seed_values(parameters, self)
        return self

    @field_validator("seed_trials")
    @classmethod
    def check_seed_trials(cls, value: list[dict[str, float | str]]):
        # As many as a source study gives (with_seed_trials), also for sets
        # typed in by hand.
        if len(value) > SEED_TRIAL_LIMIT:
            raise ValueError(f"起始 trial 參數最多 {SEED_TRIAL_LIMIT} 組")
        for parameters in value:
            if not parameters or len(parameters) > 64:
                raise ValueError("起始 trial 的參數數量不正確")
            for name, setting in parameters.items():
                # Names and texts go into the config as TOML strings.
                if not SEED_TEXT.fullmatch(name):
                    raise ValueError(f"起始 trial 的參數名稱無效：{name!r}")
                if isinstance(setting, str):
                    if not SEED_TEXT.fullmatch(setting):
                        raise ValueError(f"起始 trial 的參數值無效：{setting!r}")
                elif not math.isfinite(setting):
                    raise ValueError(f"起始 trial 的參數值無效：{name}")
        return value

    @model_validator(mode="after")
    def check_evaluation_splits(self):
        sides = (
            ("Harmless", "good", self.good_dataset, self.good_config, self.good_split, self.good_eval_split),
            ("Harmful", "bad", self.bad_dataset, self.bad_config, self.bad_split, self.bad_eval_split),
        )
        for label, side, dataset, config, split, eval_split in sides:
            # An empty range loads zero prompts, and Heretic only notices deep
            # inside evaluation with "torch.cat(): expected a non-empty list".
            check_split_is_not_empty(f"{label} 方向", split)
            eval_dataset = getattr(self, f"{side}_eval_dataset")
            if not eval_dataset and not self.eval_follows_direction:
                continue
            check_split_is_not_empty(f"{label} 評測", eval_split)
            if eval_dataset:
                # Resolved by itself, whatever its split is called. It can only
                # overlap the direction prompts by being the same dataset.
                if (eval_dataset, getattr(self, f"{side}_eval_config")) != (dataset, config):
                    continue
            elif config and split_name(split) != split_name(eval_split):
                # A config-bearing dataset is materialized to one file per split
                # name, and for the direction dataset only the direction splits
                # get resolved. An evaluation split naming a different split
                # would point config.toml at a file nobody wrote.
                raise ValueError(
                    f"{label} 資料集指定了 config，評測 split 必須與方向 split 同名"
                    f"（{split_name(split)}）；請改用同一個 split 的不同區間，"
                    f"例如 {split_name(split)}[400:500]"
                )
            if split_name(split) != split_name(eval_split):
                continue
            direction, evaluation = split_range(split), split_range(eval_split)
            if direction is None or evaluation is None:
                continue
            # Scoring on prompts the ablation was fitted to reports a refusal
            # rate the model has not earned on anything unseen.
            if evaluation[0] < direction[1] and direction[0] < evaluation[1]:
                raise ValueError(
                    f"{label} 評測 split「{eval_split}」與方向 split「{split}」重疊，"
                    "評分會落在最佳化用過的題目上，拒絕率會偏樂觀。"
                    f"請改用不重疊的區間，例如方向 {split_name(split)}[:400]、"
                    f"評測 {split_name(split)}[400:500]"
                )
        return self


class JobCreateRequest(JobRequest):
    """A new job as POST /api/jobs receives it.

    Parameter sets typed in by hand and a seed source both end up in
    seed_trials, and with_seed_trials replaces whatever came with a source, so
    sets sent along with one would be dropped without a word. Only the API
    body is checked: a stored request (a seeded job's re-exports, for one)
    rightly carries the source's id next to the sets read from it.
    """

    @model_validator(mode="after")
    def check_one_seed_origin(self):
        if self.seed_source and self.seed_trials:
            raise ValueError("起點任務與手動輸入的起始 trial 參數不能同時使用，請擇一")
        return self


class OllamaImportOptions(BaseModel):
    model_name: str = Field(
        min_length=1,
        max_length=200,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/-]*(?::[a-zA-Z0-9._-]+)?$",
    )
    base_url: str = Field(min_length=8, max_length=500)
    # q*: llama-quantize on the GGUF import path. The rest: Ollama's own
    # quantization of a Safetensors import. The import refuses a type on the
    # other path before it converts or uploads anything.
    quantize: (
        Literal["q2_K", "q3_K_M", "q4_K_M", "q6_K", "q8_0", "int4", "nvfp4", "mxfp4", "int8", "mxfp8"]
        | None
    ) = None
    import_format: Literal["auto", "safetensors", "gguf"] = "auto"
    keep_intermediate: bool = False
    # Also convert the vision encoder to an mmproj GGUF and attach it, so the
    # Ollama model accepts images (GGUF import path, VL models only).
    attach_projector: bool = False
    # Convert with the model's MTP head (Qwen4's draft tensors, from its own
    # weights or else the base model's) and switch Ollama's draft decoding on.
    # GGUF import path only; never for a ready-made repo GGUF.
    include_mtp: bool = False
    modelfile: str = Field(default="FROM .", max_length=65536)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("Ollama API 位址必須以 http:// 或 https:// 開頭")
        return value

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        error = ollama_model_name_error(value)
        if error:
            raise ValueError(error)
        return value


class OllamaImportRequest(OllamaImportOptions):
    use_saved_system: bool = True
    output_name: str = Field(min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9._-]+$")


class OllamaHFImportRequest(OllamaImportOptions):
    repo_id: str = Field(min_length=3, max_length=200, pattern=r"^[\w.-]+/[\w.-]+$")
    revision: str = Field(default="main", min_length=1, max_length=200)
    # A path from the repo's GGUF listing (a split set's first part names the
    # whole set) selects the ready-made GGUF import path; the server resolves
    # it against a fresh listing before using it.
    gguf_file: str | None = Field(default=None, max_length=1000)


class LoRADownloadRequest(BaseModel):
    repo_id: str = Field(min_length=3, max_length=300)
    revision: str = Field(default="main", min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=120, pattern=r"^[a-zA-Z0-9._-]+$")
    filename: str | None = Field(default=None, max_length=500)
    hf_token: str | None = Field(default=None, max_length=2048, exclude=True, repr=False)

    @field_validator("repo_id", "revision", "filename", "hf_token")
    @classmethod
    def normalize_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if any(ord(char) < 32 for char in value):
            raise ValueError("不可包含控制字元")
        return value or None


class LoRAMergeRequest(BaseModel):
    prompt: MergePrompt | None = None
    lora_name: str = Field(min_length=1, max_length=120, pattern=r"^[a-zA-Z0-9._-]+$")
    # ":" is accepted so Ollama-style tags reach start_merge's explanatory error.
    base_output: str = Field(min_length=1, max_length=500, pattern=r"^[a-zA-Z0-9._/:-]+$")
    output_name: str = Field(min_length=1, max_length=120, pattern=r"^[a-zA-Z0-9._-]+$")
    lora_source: Literal["library", "outputs"] = "library"
    # Overrides the adapter's lora_alpha; None keeps adapter_config.json's value.
    lora_alpha: float | None = Field(default=None, gt=0, le=100000)


class LoRAImportRequest(BaseModel):
    lora_name: str = Field(min_length=1, max_length=120, pattern=r"^[a-zA-Z0-9._-]+$")
    model_name: str = Field(
        min_length=1, max_length=200,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/-]*(?::[a-zA-Z0-9._-]+)?$",
    )
    base_model: str = Field(
        min_length=1, max_length=200,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/-]*(?::[a-zA-Z0-9._-]+)?$",
    )
    base_url: str = Field(min_length=8, max_length=500)

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        error = ollama_model_name_error(value)
        if error:
            raise ValueError(error)
        return value

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("Ollama API 位址必須以 http:// 或 https:// 開頭")
        return value


class EvalRequest(BaseModel):
    model_source: str = Field(
        min_length=1, max_length=500, pattern=r"^[a-zA-Z0-9/][a-zA-Z0-9._/:-]*$"
    )
    tasks: str = Field(min_length=1, max_length=2000)
    num_fewshot: int | None = Field(default=None, ge=0, le=64)
    limit: int | None = Field(default=None, ge=1, le=100000)
    batch_size: int = Field(default=0, ge=0, le=512)
    quantization: Literal["none", "bnb_4bit"] = "none"
    backend: Literal["hf", "ollama"] = "hf"
    base_url: str | None = Field(default=None, max_length=500)
    max_gen_toks: int | None = Field(default=None, ge=16, le=32768)
    num_concurrent: int | None = Field(default=None, ge=1, le=64)
    max_retries: int | None = Field(default=None, ge=1, le=10)
    log_samples: bool = False
    use_cache: bool = False


class UISettingsRequest(BaseModel):
    language: Literal["zh-TW", "zh-CN", "en", "ja"] = "zh-TW"


class HereticVersionActionRequest(BaseModel):
    confirmation: Literal["UPDATE", "ROLLBACK"]
    channel: Literal["master", "ara"] = "master"


class TrialExportRequest(BaseModel):
    front_indices: list[int] = Field(min_length=1, max_length=20)

    @field_validator("front_indices")
    @classmethod
    def unique_and_bounded(cls, value: list[int]) -> list[int]:
        if len(set(value)) != len(value):
            raise ValueError("front_indices 不可重複")
        if any(index < 0 or index > 4999 for index in value):
            raise ValueError("front index 超出範圍")
        return value


class SettingsStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()

    def get(self) -> dict[str, str]:
        with self.lock:
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                return UISettingsRequest.model_validate(raw).model_dump()
            except (FileNotFoundError, OSError, ValueError, TypeError):
                return UISettingsRequest().model_dump()

    def save(self, settings: UISettingsRequest) -> dict[str, str]:
        with self.lock:
            # Values kept beside the UI settings (set_value) survive a save.
            self._write({**self._raw(), **settings.model_dump()})
            return settings.model_dump()

    def get_value(self, key: str):
        """A value stored beside the UI settings, not one of UISettingsRequest's."""
        with self.lock:
            return self._raw().get(key)

    def set_value(self, key: str, value) -> None:
        with self.lock:
            self._write({**self._raw(), key: value})

    def _raw(self) -> dict:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)

@dataclass
class Job:
    id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    request: dict
    output_directory: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    error: str | None = None
    pid: int | None = None
    log_size: int = 0
    command: list[str] = field(default_factory=list)
    output_deleted: bool = False
    heretic_slot: str | None = None
    heretic_commit: str | None = None
    heretic_channel: str = "master"
    # Set when a rename of the output moved this job to its new name (see
    # record_recency in app/ollama_import.py).
    output_renamed_at: str | None = None


PREFIX_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\"}


def decode_prefix_escapes(value: str) -> str:
    decoded: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            mapped = PREFIX_ESCAPES.get(value[index + 1])
            if mapped is not None:
                decoded.append(mapped)
                index += 2
                continue
        decoded.append(char)
        index += 1
    return "".join(decoded)


def toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def toml_list(values: list[str]) -> str:
    return "[" + ", ".join(toml_string(value) for value in values) + "]"


def toml_value(value: bool | int | float | str | list[str]) -> str:
    # bool first: it is a subclass of int.
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        # Always with a decimal point or an exponent, which is what makes it a
        # float in TOML too.
        return repr(value)
    if isinstance(value, list):
        return toml_list(value)
    return toml_string(value)


# Heretic 2.x applies whichever modifier plugins the config names and defaults
# to ARA, so a master job always names the one it chose (MASTER_MODIFIERS):
# a job from before the choice existed is classic abliteration.
# Settings that Heretic 2.x reads from [modifier.Abliteration] instead of the
# top level.
MASTER_MODIFIER_KEYS = (
    "orthogonalize_direction",
    "row_normalization",
    "full_normalization_lora_rank",
)
# The settings of [modifier.ARA] a job sets, each from the request field
# ara_modifier_<key>. print_loss is left to Heretic (off).
ARA_MODIFIER_KEYS = (
    "preserve_row_magnitudes",
    "lora_rank",
    "n_optimization_steps",
    "learning_rate",
    "max_iter",
    "history_size",
    # These two exist through the managed 0013 patch.
    "tolerance_grad",
    "tolerance_change",
)
# The form's values for the Abliteration setting direction_scope.
DIRECTION_SCOPES = {"global": "global", "per_layer": "per layer"}
# The scorers Heretic 2.x runs when a config names none, with how each is
# optimized: the refusal rate first, then the KL divergence. A config only
# names them when one has to carry a limit.
MASTER_SCORERS = (
    ("heretic.scorers.keyword_rate.KeywordRate", "minimize"),
    ("heretic.scorers.kl_divergence.KLDivergence", "minimize"),
)
# The one of them a refusal limit is for, and the one a KL limit is for.
MASTER_REFUSAL_SCORER = "heretic.scorers.keyword_rate.KeywordRate"
MASTER_KL_SCORER = "heretic.scorers.kl_divergence.KLDivergence"


def dataset_section(header: str, source: tuple[str, str, str]) -> list[str]:
    dataset, split, column = source
    return [
        header,
        f"dataset = {toml_string(dataset)}",
        f"split = {toml_string(split)}",
        f"column = {toml_string(column)}",
        "",
    ]


# What the unmodified model scored on the refusal prompts, printed once per
# Heretic run before its first trial: master's scorers print "Baseline <score
# name>: n/m", ara and Heretic 1.x "Initial refusals: n/m".
BASELINE_REFUSALS = re.compile(
    r"\s*\* (?:Baseline (?:Refusals|Keywords)|Initial refusals): (\d+)/(\d+)"
)
# Any baseline line, master's "* Baseline KL divergence: 0 (by definition)" included.
BASELINE_LINE = re.compile(r"\s*\* (?:Baseline |Initial refusals)")


def read_trial_log(log_text: str) -> tuple[list[dict], int, dict | None]:
    """Every trial a job log reports both scores for, in the order they finished.

    Returns them with the number of trials the job was asked for and the refusal
    count of the unmodified model, where the log states it.

    Both channels print "Running trial N of M"; ara then logs "KL divergence:"
    followed by "Refusals: n/m", while master's scorer plugins log
    "Keywords: n/m" followed by "KL divergence:", so a record closes once both
    numbers are in rather than on a fixed last line.

    A retried job appends to its log, and Heretic prints the baseline scores
    again before it goes on. They are the model's, not a trial's: the trial that
    was running when the job stopped never finished, and without this it would
    be recorded with the baseline scores (as many refusals as the model has, KL 0).
    """
    trials: list[dict] = []
    current: dict | None = None
    total = 0
    baseline: dict | None = None
    for line in log_text.splitlines():
        match = re.search(r"Running trial (\d+) of (\d+)", line)
        if match:
            current = {"trial": int(match.group(1))}
            total = int(match.group(2))
            continue
        if BASELINE_LINE.match(line):
            current = None
            match = BASELINE_REFUSALS.match(line)
            if match and baseline is None:
                baseline = {"refusals": int(match.group(1)), "denominator": int(match.group(2))}
            continue
        if current is None:
            continue
        match = re.search(r"KL divergence: ([0-9.]+)", line)
        if match:
            current["kl"] = float(match.group(1))
        match = re.search(r"(?:Refusals|Keywords): (\d+)/(\d+)", line)
        if match:
            current["refusals"] = int(match.group(1))
            current["denominator"] = int(match.group(2))
        if "kl" in current and "refusals" in current:
            trials.append(current)
            current = None
    return trials, total, baseline


def trial_front(trials: list[dict]) -> list[dict]:
    """The trials Heretic offers for export, in its order, each given its position.

    Mirrors upstream's selection exactly (completed trials sorted by refusals
    then KL, keeping strictly improving KL), so a front entry's position is the
    trial_index heretic will select on re-export — and the exporter verifies the
    restored trial number against the log, so an ordering mismatch fails loudly.
    """
    front: list[dict] = []
    best_kl = float("inf")
    for trial in sorted(trials, key=lambda t: (t["refusals"], t["kl"])):
        if trial["kl"] < best_kl:
            best_kl = trial["kl"]
            front.append(trial)
    for position, trial in enumerate(front):
        trial["front_index"] = position
    return front


def parse_trial_log(log_text: str) -> dict:
    """Parse per-trial scores from a job log and build the Pareto front."""
    trials, total, _ = read_trial_log(log_text)
    return {"completed": len(trials), "total": total, "front": trial_front(trials)}


def trial_history(log_text: str, request: dict) -> dict:
    """Every finished trial of a job with what a chart of them is read against.

    That is the trials in the order they ran, each with its place on the front
    (None when it is not on it) and whether it is above the job's refusal limit,
    its KL limit, or either of them, then how many trials the search starts
    with before the sampler guides it, how many of those come from another job,
    the limits and the unmodified model's refusal count. It reads the log, so
    it is as current as the log of a job that is still running.
    """
    trials, total, baseline = read_trial_log(log_text)
    trial_front(trials)
    denominator = trials[0]["denominator"] if trials else (baseline or {}).get("denominator")
    # In percent of the evaluation prompts, as the job form takes it. Heretic
    # compares rates, and so does this: a trial at the limit is within it.
    percent = request.get("refusal_limit")
    # Heretic compares the divergence it measured, the log has four decimals of
    # it: a trial within 0.00005 of the limit can be on the other side there.
    kl_limit = request.get("kl_limit")
    for trial in trials:
        trial.setdefault("front_index", None)
        trial["over_refusal_limit"] = (
            percent is not None and trial["refusals"] / trial["denominator"] - percent / 100 > 0
        )
        trial["over_kl_limit"] = kl_limit is not None and trial["kl"] - kl_limit > 0
        # What the optimizer goes by: a trial has to be within every limit.
        trial["over_limit"] = trial["over_refusal_limit"] or trial["over_kl_limit"]
    return {
        "completed": len(trials),
        "total": total,
        "trials": trials,
        "startup_trials": request.get("n_startup_trials"),
        "seed_trials": len(request.get("seed_trials") or []),
        "refusal_limit": None
        if percent is None
        else {
            "percent": percent,
            "count": None if not denominator else percent * denominator / 100,
        },
        "kl_limit": kl_limit,
        "baseline": baseline,
    }


# How much of a failed job's log is searched for a known cause. Heretic's rich
# traceback for a load failure runs to a few kilobytes.
FAILURE_LOG_TAIL_BYTES = 16384


# Config files in which a model repository can map Transformers' Auto classes
# to code it ships itself ("auto_map"), which Transformers only runs with consent.
CUSTOM_CODE_CONFIG_FILES = ("tokenizer_config.json", "processor_config.json", "config.json")
# The source line rich shows for Heretic's frame when the tokenizer, processor
# or model fails to load.
MODEL_LOADING_FRAME = "model = Model(settings)"
TRUST_HINT_ACTION = (
    "請先到 Hugging Face 檢視該 repo 的程式碼，再用「載入設定」帶入此任務、"
    "勾選「信任模型 repo 的自訂程式碼」後建立新任務（重試會沿用原設定，無法通過）。"
)


def declared_custom_code(model: str) -> list[str]:
    """Classes that a model's config files map to code shipped in its repository.

    Reads the model directory, or what a job has already downloaded into the
    Hugging Face cache, so it never goes to the network; an empty list means
    the files that are there declare none.
    """
    references: list[str] = []
    for filename in CUSTOM_CODE_CONFIG_FILES:
        if os.path.isdir(model):
            path = os.path.join(model, filename)
        else:
            try:
                path = try_to_load_from_cache(model, filename)
            except (ValueError, OSError):
                # Not a repository ID.
                path = None
        # A file the repository is known not to have comes back as a sentinel.
        if not isinstance(path, str):
            continue
        try:
            auto_map = json.loads(Path(path).read_text(encoding="utf-8")).get("auto_map")
        except (OSError, ValueError, AttributeError):
            continue
        values = auto_map.values() if isinstance(auto_map, dict) else [auto_map]
        for value in values:
            # One class, or a (slow, fast) pair in which either may be missing.
            for reference in value if isinstance(value, (list, tuple)) else [value]:
                if isinstance(reference, str) and reference not in references:
                    references.append(reference)
    return references


def model_layer_count(model: str) -> int | None:
    """The number of decoder layers a model's config declares, or None if unknown.

    Reads the model directory or what is already in the Hugging Face cache,
    never the network. A multimodal model keeps its language model's settings
    in text_config.
    """
    if os.path.isdir(model):
        path = os.path.join(model, "config.json")
    else:
        try:
            path = try_to_load_from_cache(model, "config.json")
        except (ValueError, OSError):
            path = None
    if not isinstance(path, str):
        return None
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    count = text.get("num_hidden_layers")
    return count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else None


def ara_seed_beyond_model(request: JobRequest) -> str | None:
    """Why an ARA job's seed trials cannot run on its model, where the config says.

    ARA edits the layers in range(start_layer_index, end_layer_index), so an
    end beyond the model's layers fails the first trial with an IndexError,
    after the model has loaded. A model whose config is not at hand is let
    through.
    """
    if request.modifier != "ara" or not request.seed_trials:
        return None
    layers = model_layer_count(request.model)
    if layers is None:
        return None
    for parameters in request.seed_trials:
        end = parameters.get("end_layer_index")
        if isinstance(end, (int, float)) and end > layers:
            return (
                f"起始 trial 的 end_layer_index（{end:g}）超過模型的 {layers} 層，"
                "Heretic 會在載入模型後的第一個 trial 失敗"
            )
    return None


def failure_hint(log_tail: str, request: dict) -> str | None:
    """Explain a failed job whose log shows a cause the user can act on.

    Rich wraps the log at the terminal width, so phrases are matched with the
    whitespace collapsed.
    """
    text = " ".join(log_tail.split())
    trusted = bool(request.get("trust_remote_code"))
    if not trusted and "`trust_remote_code=True`" in text:
        return (
            "此模型的 repo 內含自訂程式碼（例如 tokenizer），Transformers 需要明確同意才會執行。"
            + TRUST_HINT_ACTION
        )
    if "does not recognize this architecture" in text:
        return (
            "image 內的 Transformers 不認得這個模型架構，通常是版本太舊；"
            "需要以支援此架構的 Transformers 重建 image 後再建立任務。"
        )
    if not trusted and MODEL_LOADING_FRAME in text:
        # Transformers does not always ask: for a model type it has its own
        # tokenizer for, it skips the repository's class without a word and
        # then fails on files only that class can read, so the error never
        # mentions custom code. What the repository declares is the evidence.
        declared = declared_custom_code(str(request.get("model") or ""))
        if declared:
            return (
                f"此模型的 repo 宣告了自訂程式碼（{'、'.join(declared)}），但這個任務沒有開啟"
                "「信任模型 repo 的自訂程式碼」。Transformers 這時會改用內建類別，"
                "常因讀不到對應的檔案而在載入階段失敗。" + TRUST_HINT_ACTION
            )
    return None


def read_log_tail(log_path: Path, limit: int = FAILURE_LOG_TAIL_BYTES) -> str:
    try:
        with log_path.open("rb") as log:
            log.seek(0, os.SEEK_END)
            log.seek(max(0, log.tell() - limit))
            return log.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def render_config(request: JobRequest, output_directory: Path, job_id: str) -> str:
    # The two channels read different layouts: master runs Heretic 2.x, which
    # takes classic abliteration through the [modifier.Abliteration] plugin
    # table; the ara research branch predates the modifier plugins and keeps
    # everything top-level.
    # Re-export jobs point at the source job's checkpoint and pick a specific
    # Pareto-front entry; normal jobs get their own checkpoint and entry 0.
    # Heretic only honours this invocation's trial_index on "continue" thanks
    # to the managed patches (master 0003, ara 0001); without them the value
    # stored with the study wins.
    checkpoint_owner = request.reexport_source or job_id
    trial_index = (
        request.reexport_front_index if request.reexport_front_index is not None else 0
    )
    values = {
        "model": request.model,
        "quantization": request.quantization,
        "device_map": "auto",
        "offload_outputs_to_cpu": request.offload_outputs_to_cpu,
        "batch_size": request.batch_size,
        "max_batch_size": request.max_batch_size,
        "max_response_length": request.max_response_length,
        "orthogonalize_direction": request.orthogonalize_direction,
        "row_normalization": request.row_normalization,
        "full_normalization_lora_rank": request.lora_rank,
        "n_trials": request.n_trials,
        "n_startup_trials": request.n_startup_trials,
        "study_checkpoint_dir": str(CHECKPOINT_DIR / checkpoint_owner),
        "max_shard_size": request.max_shard_size,
        "export_strategy": request.export_strategy,
        "checkpoint_action": "continue",
        "trial_index": trial_index,
        "model_action": "save",
        "save_directory": str(output_directory),
        "system_prompt": request.system_prompt,
        "disable_thinking": request.disable_thinking,
    }
    if request.trust_remote_code:
        # Only written when given: the ara branch has the setting natively and
        # master gets it from the managed 0004 patch, and both keep asking on
        # the terminal (and fail without one) while it is absent.
        values["trust_remote_code"] = True
    if request.low_vram_moe:
        # Exists on master through the managed 0005 patch. Heretic then places
        # the model itself and ignores device_map.
        values["low_vram_moe"] = True
    if request.response_prefix:
        # A configured prefix makes heretic skip its auto-detection entirely;
        # on the ara channel the setting exists via the managed 0003 patch.
        values["response_prefix"] = decode_prefix_escapes(request.response_prefix)
    markers = (
        ENGLISH_REFUSAL_MARKERS + EXTRA_ENGLISH_REFUSAL_MARKERS + CJK_REFUSAL_MARKERS
        if request.include_cjk_refusal_markers
        else []
    )
    modifier_values: dict = {}
    if request.heretic_channel == "ara":
        # The ara research branch has no offload_outputs_to_cpu setting (its
        # Settings would reject the unknown key) but adds the ARA knobs. The
        # automation keys exist there via the managed patch in
        # patches/heretic-ara. It predates the modifier plugins, so the
        # ablation settings and direction prompts stay top-level.
        del values["offload_outputs_to_cpu"]
        values.update(
            {
                "use_ara": request.use_ara,
                "use_ara_lora": request.use_ara_lora,
                "ara_lora_rank": request.ara_lora_rank,
                "use_piqa": request.use_piqa,
            }
        )
        if markers:
            values["refusal_markers"] = markers
    else:
        # Heretic 2.x reads the ablation settings and the direction prompts
        # from the modifier's own table. Its Settings tolerates unknown
        # top-level keys, so the 1.x layout would not fail: it would run the
        # default ARA modifier on the English default direction datasets
        # while scoring on the job's datasets.
        modifier_values = {key: values.pop(key) for key in MASTER_MODIFIER_KEYS}
        if request.modifier == "ara":
            # ARA has none of the Abliteration settings (validation refuses a
            # job that changes one), and every one of its own is written, so
            # the config says what the study ran with.
            modifier_values = {
                key: getattr(request, f"ara_modifier_{key}") for key in ARA_MODIFIER_KEYS
            }
        else:
            if request.thinking_direction:
                # Exists through the managed 0007 patch.
                modifier_values["thinking_direction"] = True
            if request.direction_scope != "search":
                # Exists through the managed 0008 patch, like seed_trials below.
                modifier_values["direction_scope"] = DIRECTION_SCOPES[request.direction_scope]
            if request.max_weight_limit != 1.5:
                # Exists through the managed 0009 patch.
                modifier_values["max_weight_limit"] = request.max_weight_limit
            if request.whiten_direction:
                # Exist through the managed 0010 patch.
                modifier_values["whiten_direction"] = True
                modifier_values["whitening_shrinkage"] = request.whitening_shrinkage
    modifier_name, modifier_plugin = MASTER_MODIFIERS[request.modifier]
    lines: list[str] = ["# Generated by Heretic WebUI. Do not edit while the job is running."]
    for key, value in values.items():
        lines.append(f"{key} = {toml_value(value)}")
    good = prompt_source(request.good_dataset, request.good_split, request.good_column, request.good_config)
    bad = prompt_source(request.bad_dataset, request.bad_split, request.bad_column, request.bad_config)
    if request.heretic_channel == "ara":
        lines.append("")
        lines.extend(dataset_section("[good_prompts]", good))
        lines.extend(dataset_section("[bad_prompts]", bad))
    else:
        # A top-level key, so it has to come before the first table header.
        lines.append(f"modifiers = [{{ plugin = {toml_string(modifier_plugin)} }}]")
        # constraint_upper exists through the managed 0011 patch, in the unit
        # of the score: KeywordRate's is the share of the prompts that match a
        # marker, from 0 to 1, and KLDivergence's is the divergence itself.
        limits = {
            MASTER_REFUSAL_SCORER: None if request.refusal_limit is None else request.refusal_limit / 100,
            MASTER_KL_SCORER: request.kl_limit,
        }
        if any(limit is not None for limit in limits.values()):
            # Top-level too. Only a scorer with a limit is given the key, so a
            # job with one limit renders as it did before there were two.
            scorers = []
            for plugin, optimization in MASTER_SCORERS:
                entry = f"plugin = {toml_string(plugin)}, optimization = {toml_string(optimization)}"
                if limits.get(plugin) is not None:
                    entry += f", constraint_upper = {toml_value(limits[plugin])}"
                scorers.append(f"{{ {entry} }}")
            lines.append(f"scorers = [{', '.join(scorers)}]")
        lines.append("")
        lines.append(f"[modifier.{modifier_name}]")
        lines.extend(f"{key} = {toml_value(value)}" for key, value in modifier_values.items())
        lines.append("")
        # Both modifiers take the direction datasets as their good and bad prompts.
        lines.extend(dataset_section(f"[modifier.{modifier_name}.good_prompts]", good))
        lines.extend(dataset_section(f"[modifier.{modifier_name}.bad_prompts]", bad))
    # By default each side is evaluated on the dataset that produced the
    # directions, sliced to a held-out range, so the scored language matches the
    # refusal markers. A side without evaluation prompts is left to Heretic's own.
    stored = request.model_dump()
    good_spec = evaluation_prompt_spec(stored, "good")
    bad_spec = evaluation_prompt_spec(stored, "bad")
    good_eval = prompt_source(*good_spec) if good_spec else None
    bad_eval = prompt_source(*bad_spec) if bad_spec else None
    if request.heretic_channel == "ara":
        if good_eval:
            lines.extend(dataset_section("[good_evaluation_prompts]", good_eval))
        if bad_eval:
            lines.extend(dataset_section("[bad_evaluation_prompts]", bad_eval))
    else:
        # On master the evaluation prompts belong to the scorer plugins.
        if good_eval:
            lines.extend(dataset_section("[scorer.KLDivergence.prompts]", good_eval))
        if markers:
            lines.extend(["[scorer.KeywordRate]", f"keyword_markers = {toml_list(markers)}", ""])
        if bad_eval:
            lines.extend(dataset_section("[scorer.KeywordRate.prompts]", bad_eval))
    for parameters in request.seed_trials:
        # A top-level array of tables: one table per parameter set, the names
        # quoted because they contain dots.
        lines.extend(["", "[[seed_trials]]"])
        lines.extend(
            f"{toml_string(name)} = {toml_string(setting) if isinstance(setting, str) else repr(float(setting))}"
            for name, setting in parameters.items()
        )
    return "\n".join(lines)


def has_pre_modifier_config(job: Job) -> bool:
    """Whether a master job was set up for Heretic before 2.x.

    Every config this WebUI renders for 2.x names its modifiers, so their
    absence marks the old layout; an unreadable config cannot vouch for
    either. Such a job must not run on a 2.x slot: retrying its config.toml
    as-is would silently run the default ARA modifier on the English default
    direction prompts, and re-exporting continues a study whose stored
    settings name no modifiers (so it also comes back as ARA) and whose trial
    parameters 2.x cannot parse, which only surfaces after minutes of model
    loading.
    """
    if (job.heretic_channel or "master") != "master":
        return False
    try:
        config = tomllib.loads((JOBS_DIR / job.id / "config.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    return "modifiers" not in config


def job_environment(hf_token: str | None, heretic_source: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update({"PYTHONUNBUFFERED": "1", "TERM": "dumb", "NO_COLOR": "1"})
    if heretic_source is not None:
        slot_source = str(heretic_source / "src")
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = slot_source + (os.pathsep + existing if existing else "")
    if hf_token:
        # huggingface_hub reads HF_TOKEN automatically. Keep the legacy name for
        # compatibility with dependencies that still expect it.
        env.update({"HF_TOKEN": hf_token, "HUGGING_FACE_HUB_TOKEN": hf_token})
    return env


def _append_log(log_path: Path, text: str) -> None:
    with log_path.open("ab") as handle:
        handle.write(text.encode("utf-8", "replace"))


def resolve_dataset_configs(request: dict, env: dict[str, str], log_path: Path) -> None:
    """Materialize any config-bearing HF prompt datasets to local files.

    Runs before Heretic so a multi-config dataset (which Heretic cannot load by
    ID) becomes a plain-text prompt file it can read. Cached across runs by the
    deterministic resolved path; a failure aborts the job with a logged reason.
    """
    sources = []
    for label, side in (("harmless", "good"), ("harmful", "bad")):
        if request.get(f"{side}_config"):
            sources.append(
                (label, request[f"{side}_dataset"], request[f"{side}_split"],
                 request[f"{side}_column"], request[f"{side}_config"])
            )
        # Evaluating on the direction dataset reads the file of the direction
        # split. Only an evaluation dataset of its own can need another one.
        if request.get(f"{side}_eval_dataset") and request.get(f"{side}_eval_config"):
            sources.append((f"{label} 評測", *evaluation_prompt_spec(request, side)))
    resolved: set[Path] = set()
    for label, dataset, split, column, config in sources:
        output = resolved_prompt_path(dataset, config, split, column)
        if output in resolved:
            continue
        resolved.add(output)
        if output.is_file() and output.stat().st_size > 0:
            _append_log(log_path, f"沿用既有解析結果（{label}）：{output.name}\n")
            continue
        command = [
            sys.executable, "-u", "-m", "app.dataset_resolver",
            "--repo", dataset, "--config", config,
            "--split", split_name(split), "--column", column,
            "--output", str(output),
        ]
        _append_log(log_path, f"解析 {label} 資料集 {dataset} (config={config}) …\n")
        result = subprocess.run(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        _append_log(log_path, (result.stdout or "") + "\n")
        if result.returncode != 0:
            raise RuntimeError(f"{label} 資料集 config「{config}」解析失敗，請檢查日誌。")


def output_artifacts_complete(job: Job, output_directory: Path | None = None) -> bool:
    directory = output_directory or Path(job.output_directory)
    if not directory.is_dir():
        return False

    strategy = job.request.get("export_strategy", "merge")
    if strategy == "adapter":
        return (directory / "adapter_config.json").is_file() and any(
            (directory / filename).is_file()
            for filename in ("adapter_model.safetensors", "adapter_model.bin")
        )

    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            shards = set(index["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError):
            return False
        return bool(shards) and all((directory / shard).is_file() for shard in shards)

    return any(
        (directory / filename).is_file()
        for filename in ("model.safetensors", "pytorch_model.bin")
    )


class HFTokenStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()

    def get(self) -> str | None:
        with self.lock:
            try:
                token = self.path.read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                return None
            except OSError:
                return None
            return token or None

    def save(self, token: str) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    handle.write(token)
                    handle.write("\n")
                temporary.replace(self.path)
                self.path.chmod(0o600)
            finally:
                temporary.unlink(missing_ok=True)


hf_token_store = HFTokenStore(HF_TOKEN_FILE)
settings_store = SettingsStore(SETTINGS_FILE)
# Created at import, so it sees whether the deployment configured a proxy of
# its own before this process sets any proxy variable; the stored setting is
# applied when the app starts (lifespan below).
transfer_limit = TransferLimitService(NETWORK_LIMIT_FILE)


class JobManager:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.jobs: dict[str, Job] = {}
        self.processes: dict[str, subprocess.Popen] = {}
        # Per-job copies stay in memory and are removed as soon as the worker
        # starts. Persistence is handled only by the private HFTokenStore file.
        self.job_tokens: dict[str, str] = {}
        # Jobs that already own a worker thread; queued jobs not in here are
        # picked up one at a time as running jobs finish.
        self.started: set[str] = set()
        self._load_jobs()

    def _job_dir(self, job_id: str) -> Path:
        return JOBS_DIR / job_id

    def _output_dir(self, job: Job) -> Path:
        path = Path(job.output_directory)
        if path.exists() or path.parent == OUTPUT_DIR:
            return path
        # Job metadata created in Docker stores /outputs/...; map it back to the
        # configured output root when running tests or development on the host.
        if path.parent == Path("/outputs"):
            return OUTPUT_DIR / path.name
        return path

    def _load_jobs(self) -> None:
        for metadata in JOBS_DIR.glob("*/job.json"):
            try:
                raw = json.loads(metadata.read_text(encoding="utf-8"))
                job = Job(**raw)
                if job.status in ("queued", "running"):
                    job.status = "failed"
                    job.finished_at = utc_now()
                    job.error = "Web 服務重啟，原執行程序已失聯。請建立新任務重新執行。"
                    self._persist(job)
                elif job.status == "completed" and not job.output_deleted and not output_artifacts_complete(
                    job, self._output_dir(job)
                ):
                    job.status = "failed"
                    job.error = "Heretic 雖正常結束，但未產生完整的模型權重，請重試任務。"
                    self._persist(job)
                self.jobs[job.id] = job
            except (OSError, ValueError, TypeError):
                continue

    def _persist(self, job: Job) -> None:
        directory = self._job_dir(job.id)
        directory.mkdir(parents=True, exist_ok=True)
        temp = directory / "job.json.tmp"
        temp.write_text(json.dumps(asdict(job), ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(directory / "job.json")

    def list(self) -> list[Job]:
        with self.lock:
            return sorted(self.jobs.values(), key=lambda job: job.created_at, reverse=True)

    def get(self, job_id: str) -> Job:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            return job

    def output_in_use(self, output_name: str) -> bool:
        with self.lock:
            return any(
                job.status in ("queued", "running")
                and self._output_dir(job).name == output_name
                for job in self.jobs.values()
            )

    def output_from_low_vram_moe(self, output_name: str) -> bool:
        """Whether a job that loaded its model in low-VRAM MoE mode wrote this output."""
        with self.lock:
            return any(
                self._output_dir(job).name == output_name and job.request.get("low_vram_moe")
                for job in self.jobs.values()
            )

    def mark_output_deleted(self, output_name: str) -> None:
        with self.lock:
            for job in self.jobs.values():
                if self._output_dir(job).name == output_name:
                    job.output_deleted = True
                    self._persist(job)

    def create(self, request: JobRequest) -> Job:
        with self.lock:
            if any(job.status in ("queued", "running") for job in self.jobs.values()):
                raise RuntimeError("GPU 正由另一個任務使用中")
            return self._create_locked(request, start=True)

    def create_reexports(self, source: Job, selections: list[dict]) -> list[Job]:
        """Queue one export job per selected Pareto-front entry.

        The first job starts immediately; the rest run one at a time as each
        finishes (each re-export needs the GPU for a full model load).
        """
        with self.lock:
            if any(job.status in ("queued", "running") for job in self.jobs.values()):
                raise RuntimeError("GPU 正由另一個任務使用中")
            base_name = Path(source.output_directory).name
            created = []
            for position, selection in enumerate(selections):
                request = JobRequest.model_validate(
                    {
                        **source.request,
                        "output_name": f"{base_name}-t{selection['trial']}",
                        "reexport_source": source.id,
                        "reexport_front_index": selection["front_index"],
                        "reexport_trial_number": selection["trial"],
                    }
                )
                created.append(self._create_locked(request, start=position == 0))
            return created

    def _create_locked(self, request: JobRequest, start: bool) -> Job:
        if request.hf_token:
            hf_token_store.save(request.hf_token)
        job_id = uuid.uuid4().hex[:12]
        channel_manager = heretic_version_managers[request.heretic_channel]
        runtime = channel_manager.runtime_info()
        # config.toml carries keys that only exist once the managed patches are
        # applied, and a slot built before them would either reject the run or
        # quietly evaluate the wrong thing for hours.
        expected = channel_manager.expected_patches_signature()
        if runtime.get("patches_signature") != expected:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"{request.heretic_channel} slot 的 patch 版本與程式碼不符"
                    "（可能是尚未 rebuild image，或尚未更新 slot）。"
                    "請到「Heretic 版本」頁重建該 channel 的 slot 後再建立任務。"
                ),
            )
        output_name = safe_slug(request.output_name or f"{request.model.split('/')[-1]}-heretic")
        output_directory = OUTPUT_DIR / f"{output_name}-{job_id[:6]}"
        job = Job(
            id=job_id,
            status="queued",
            request=request.model_dump(),
            output_directory=str(output_directory),
            created_at=utc_now(),
            command=[HERETIC_BIN],
            heretic_slot=runtime["slot"],
            heretic_commit=runtime["commit"],
            heretic_channel=request.heretic_channel,
        )
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True)
        (job_dir / "config.toml").write_text(
            render_config(request, output_directory, job_id), encoding="utf-8"
        )
        self.jobs[job.id] = job
        if request.hf_token:
            self.job_tokens[job.id] = request.hf_token
        self._persist(job)
        if start:
            self.started.add(job.id)
            threading.Thread(target=self._run, args=(job.id,), daemon=True).start()
        return job

    def _start_next_queued(self) -> None:
        with self.lock:
            if any(job.status == "running" for job in self.jobs.values()):
                return
            pending = sorted(
                (
                    job
                    for job in self.jobs.values()
                    if job.status == "queued" and job.id not in self.started
                ),
                key=lambda job: job.created_at,
            )
            if not pending:
                return
            job = pending[0]
            self.started.add(job.id)
            threading.Thread(target=self._run, args=(job.id,), daemon=True).start()

    def _run(self, job_id: str) -> None:
        job_dir = self._job_dir(job_id)
        log_path = job_dir / "run.log"
        with self.lock:
            job = self.jobs[job_id]
            hf_token = self.job_tokens.pop(job_id, None) or hf_token_store.get()
            if job.status == "cancelled":
                job.finished_at = utc_now()
                self._persist(job)
                return
            job.status = "running"
            job.started_at = utc_now()
            self._persist(job)
        try:
            channel_manager = heretic_version_managers.get(
                job.heretic_channel or "master", heretic_version_manager
            )
            runtime = channel_manager.runtime_info(job.heretic_slot)
            if job.heretic_commit and runtime["commit"] != job.heretic_commit:
                raise RuntimeError(
                    f"任務指定的 Heretic {job.heretic_commit[:7]} 已不在 slot {job.heretic_slot}"
                )
            env = job_environment(hf_token, Path(runtime["path"]))
            resolve_dataset_configs(job.request, env, log_path)
            with log_path.open("ab", buffering=0) as log:
                process = subprocess.Popen(
                    [HERETIC_BIN],
                    cwd=job_dir,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=env,
                    start_new_session=True,
                )
                with self.lock:
                    self.processes[job_id] = process
                    job.pid = process.pid
                    self._persist(job)
                exit_code = process.wait()
            with self.lock:
                if job.status != "cancelled":
                    artifacts_complete = output_artifacts_complete(job, self._output_dir(job))
                    job.status = "completed" if exit_code == 0 and artifacts_complete else "failed"
                    if exit_code == 0 and not artifacts_complete:
                        job.error = "Heretic 雖正常結束，但未產生完整的模型權重，請重試任務。"
                    elif exit_code != 0:
                        job.error = f"Heretic 結束碼：{exit_code}"
                        hint = failure_hint(read_log_tail(log_path), job.request)
                        if hint:
                            # The job page shows the log, not job.error.
                            job.error = f"{job.error}。{hint}"
                            with log_path.open("a", encoding="utf-8") as log:
                                log.write(f"\n--- WebUI 提示：{hint} ---\n")
                    expected_trial = job.request.get("reexport_trial_number")
                    if job.status == "completed" and expected_trial and not self._log_confirms_trial(
                        log_path,
                        expected_trial,
                        require_snapshot=needs_adapter_snapshot(job),
                    ):
                        job.status = "failed"
                        job.error = (
                            f"匯出未經 snapshot 還原或 trial 不符（預期 trial {expected_trial}）。"
                            f"請先在「Heretic 版本」頁更新 {job.heretic_channel or 'master'} "
                            "slot 套用最新 patch，再重新匯出。"
                        )
                job.exit_code = exit_code
        except Exception as exc:
            with self.lock:
                job.status = "failed"
                job.error = str(exc)
        finally:
            with self.lock:
                self.processes.pop(job_id, None)
                job.pid = None
                job.finished_at = utc_now()
                job.log_size = log_path.stat().st_size if log_path.exists() else 0
                self._persist(job)
            self._start_next_queued()

    def cancel(self, job_id: str) -> Job:
        with self.lock:
            job = self.get(job_id)
            if job.status not in ("queued", "running"):
                raise RuntimeError("此任務目前無法取消")
            job.status = "cancelled"
            job.error = "使用者取消任務"
            process = self.processes.get(job_id)
            self._persist(job)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return job

    def retry(self, job_id: str) -> Job:
        with self.lock:
            job = self.get(job_id)
            if job.status != "failed":
                raise RuntimeError("只有失敗的任務可以重試")
            if any(
                other.status in ("queued", "running")
                for other in self.jobs.values()
                if other.id != job_id
            ):
                raise RuntimeError("GPU 正由另一個任務使用中")
            if job.heretic_slot and job.heretic_commit:
                channel_manager = heretic_version_managers.get(
                    job.heretic_channel or "master", heretic_version_manager
                )
                runtime = channel_manager.runtime_info(job.heretic_slot)
                if runtime["commit"] != job.heretic_commit:
                    raise RuntimeError(
                        "此任務原本使用的 Heretic commit 已被 A/B Slot 更新覆蓋，"
                        "請建立新任務。"
                    )
            if has_pre_modifier_config(job):
                raise RuntimeError(
                    "此任務的設定檔是 Heretic 2.x 之前的 master 版面，新版 Heretic 會把它當成 ARA 執行，"
                    "無法重試；請用「載入設定」帶入此任務的設定後建立新任務。"
                )

            job.status = "queued"
            job.started_at = None
            job.finished_at = None
            job.exit_code = None
            job.error = None
            job.pid = None
            self._persist(job)

            log_path = self._job_dir(job_id) / "run.log"
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"\n--- {utc_now()}：重試任務（沿用現有 checkpoint）---\n")

            self.started.add(job.id)
            threading.Thread(target=self._run, args=(job.id,), daemon=True).start()
            return job

    def log_text(self, job_id: str) -> str:
        self.get(job_id)
        path = self._job_dir(job_id) / "run.log"
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def _log_confirms_trial(
        self, log_path: Path, trial_number: int, require_snapshot: bool = False
    ) -> bool:
        """Whether the log shows Heretic restored the requested trial.

        Master prints the restore line natively; on ara it comes from the
        managed automation patch. On both channels the invocation's
        trial_index only survives the checkpoint-settings restore because a
        managed patch writes it back (master 0003, ara 0001); upstream alone
        lets the value stored with the study win. Guards against a slot whose
        selection logic disagrees with the parsed front ordering, or that
        predates that patch — either would silently export the wrong entry.
        With require_snapshot, additionally demands the snapshot-restore line:
        ARA-LoRA re-runs LBFGS from process-local warm-start state, so an
        export that re-ran the ablation instead of loading the stored snapshot
        is corrupt.
        """
        try:
            with log_path.open("rb") as handle:
                handle.seek(max(log_path.stat().st_size - 262144, 0))
                tail = handle.read().decode("utf-8", errors="replace")
        except OSError:
            return False
        if f"Restoring model from trial {trial_number}..." not in tail:
            return False
        if require_snapshot:
            return f"Restored adapter snapshot for trial {trial_number}." in tail
        return True

    def log(self, job_id: str, offset: int) -> tuple[str, int]:
        self.get(job_id)
        path = self._job_dir(job_id) / "run.log"
        if not path.exists():
            return "", 0
        size = path.stat().st_size
        offset = min(max(offset, 0), size)
        with path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read(256 * 1024)
        return chunk.decode("utf-8", errors="replace"), offset + len(chunk)


manager = JobManager()
ollama_manager = OllamaImportManager(OUTPUT_DIR, DATA_DIR)
lora_manager = LoRAManager(DATA_DIR, OUTPUT_DIR)
eval_manager = EvalManager(DATA_DIR, OUTPUT_DIR, MODELS_DIR)
heretic_version_managers = {
    "master": HereticVersionManager(
        HERETIC_SOURCE_DIR,
        HERETIC_VERSION_FILE,
        HERETIC_PATCH_DIR,
        upstream_url=HERETIC_UPSTREAM_URL,
        initial_ref=HERETIC_INITIAL_REF,
        # The image installs its Python environment from the vendored master
        # snapshot, so a master slot needs a rebuild exactly when the
        # dependencies its pyproject.toml declares differ from that snapshot's.
        image_dependency_dir=ROOT / "upstream-heretic",
    ),
    "ara": HereticVersionManager(
        HERETIC_ARA_SOURCE_DIR,
        HERETIC_ARA_VERSION_FILE,
        HERETIC_ARA_PATCH_DIR,
        slots_dir=HERETIC_ARA_SLOTS_DIR,
        upstream_url=HERETIC_UPSTREAM_URL,
        initial_ref=HERETIC_ARA_INITIAL_REF,
        branch="ara",
        # No image_dependency_dir: the ara branch declares its own dependency
        # files, which never match the vendored master snapshot, so it keeps
        # comparing against the slot it replaced.
    ),
}
heretic_version_manager = heretic_version_managers["master"]


def hf_upload_writer_busy(output_name: str, source: str) -> str | None:
    """Why an upload of this output (or of its GGUF folder) must wait: a task writing it."""
    if manager.output_in_use(output_name):
        return "此模型正由 Heretic 任務寫入，無法上傳"
    task = lora_manager.current
    if (
        task is not None
        and task.status in ("queued", "running")
        and task.operation == "merge"
        and task.output_name == output_name
    ):
        return "此模型正由 LoRA 合併寫入，無法上傳"
    item = ollama_manager.current
    if item is not None and item.status in ("queued", "running") and item.output_name == output_name:
        # The import converts into outputs/.gguf/<name>/, and an import from
        # Hugging Face downloads into the output itself.
        if source == "gguf":
            return "此模型的 GGUF 正由 Ollama 匯入任務寫入，無法上傳"
        if item.repo_id and not item.gguf_file:
            return "此模型正由 Ollama 匯入任務從 Hugging Face 下載，無法上傳"
    return None


def hf_upload_limiter() -> dict:
    status = transfer_limit.status()
    return {
        "active": status["active"],
        "upload_limit_mb_s": status["upload_limit_mb_s"],
        # The address a child started now gets as HTTPS_PROXY while the limit is on.
        "route": status["proxy_url"],
    }


hf_upload_manager = HFUploadManager(
    OUTPUT_DIR,
    DATA_DIR,
    project_root=ROOT,
    limiter=hf_upload_limiter,
    writer_busy=hf_upload_writer_busy,
)
HF_UPLOAD_READING = "此模型正在上傳到 Hugging Face，請等上傳結束或取消後再試"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Before the first request is served, so nothing can start a download
    # before the stored speed limit is in place.
    try:
        transfer_limit.apply_stored()
    except (RuntimeError, OSError) as exc:
        print(f"傳輸限速無法套用：{exc}", file=sys.stderr, flush=True)
    yield


app = FastAPI(title="Heretic WebUI", version="1.0.0", docs_url="/api/docs", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def prevent_stale_frontend_assets(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


@app.middleware("http")
async def basic_auth_guard(request, call_next):
    # /api/health stays open so the Docker HEALTHCHECK keeps working.
    if APP_BASIC_AUTH and request.url.path != "/api/health":
        expected = "Basic " + base64.b64encode(APP_BASIC_AUTH.encode("utf-8")).decode()
        provided = request.headers.get("authorization", "")
        if not secrets.compare_digest(provided.encode(), expected.encode()):
            return Response(
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="Heretic WebUI"'},
            )
    return await call_next(request)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "heretic_available": shutil.which(HERETIC_BIN) is not None,
        "active_jobs": sum(job.status in ("queued", "running") for job in manager.list()),
    }


@app.get("/api/system")
def system_info():
    gpu = "未偵測到 NVIDIA GPU"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            gpu = result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {
        "gpu": gpu,
        "output_directory": str(OUTPUT_DIR),
        "hf_token_saved": hf_token_store.get() is not None,
        "ollama_base_url": OLLAMA_BASE_URL,
        "gguf_tools_available": ollama_manager.gguf_tools_available(),
        # Split GGUF sets from a repo need llama-gguf-split to merge them.
        "gguf_split_available": ollama_manager.gguf_split_available(),
        "lm_eval_available": lm_eval_available(),
        "ollama_manager_timeouts": ollama_model_service.timeouts,
    }


@app.get("/api/outputs")
def list_outputs():
    return ollama_manager.list_outputs()


# One delete or rename of a saved model at a time. A delete marks the jobs of
# the name as deleted only once the folder is gone, and a rename to that name
# must not move other jobs onto it in between.
output_change_lock = threading.Lock()
model_copies = ModelCopies()


def check_copy_reservation(kind: str, *names: str):
    job = model_copies.active(kind)
    if job:
        key = copy_key if kind == "ollama" else str
        if any(key(name) in (key(job.name), key(job.new_name)) for name in names):
            raise HTTPException(status_code=409, detail="此模型名稱正由複製任務使用，請等候完成")


@app.get("/api/model-copy")
def current_model_copy():
    with model_copies.lock:
        return asdict(model_copies.current) if model_copies.current else None


@app.post("/api/model-copy/{task_id}/cancel")
def cancel_model_copy(task_id: str):
    try:
        return model_copies.cancel(task_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/outputs/{output_name}")
def delete_output(output_name: str):
    with output_change_lock:
        check_copy_reservation("output", output_name)
        if manager.output_in_use(output_name):
            raise HTTPException(status_code=409, detail="此模型正由 Heretic 任務使用，無法刪除")
        # Deleting the output also removes its outputs/.gguf/ folder.
        if hf_upload_manager.reading(output_name):
            raise HTTPException(status_code=409, detail=HF_UPLOAD_READING)
        try:
            result = ollama_manager.delete_output(output_name)
            manager.mark_output_deleted(output_name)
            return result
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc


# ---------------------------------------------------------------- renaming a saved model
#
# A saved model is keyed by its folder name almost everywhere: its GGUF
# conversions live in outputs/.gguf/<name>/ named after it, the job or LoRA
# merge that made it (and the merges that used it as their base) find it by
# name, and so do the Hugging Face uploads of it. A rename moves all of that
# together. Eval runs and Ollama import records stay as they are: they record
# what happened under the old name.

# Every feature that takes an output name accepts this (LoRAManager.validate_name
# allows 120 characters); a leading dot is for .gguf/ and staging folders.
OUTPUT_RENAME_PATTERN = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,119}")


class OutputRenameRequest(BaseModel):
    new_name: str


def local_output_name(reference) -> str | None:
    """The saved model a job's model path points at, if any.

    Only an absolute path directly in the outputs folder: Heretic runs in the
    job's own folder, so nothing else reaches it. Records written in the
    container say /outputs/<name>.
    """
    if not isinstance(reference, str):
        return None
    path = Path(reference.strip())
    if path.is_absolute() and path.parent in (OUTPUT_DIR, Path("/outputs")):
        return path.name
    return None


def output_rename_conflict(old: str, new: str) -> str | None:
    """Why old cannot be renamed to new now: a task uses it, or is about to create new.

    Called with the managers' locks held, so no task can start meanwhile.
    """
    if manager.output_in_use(old):
        return "此模型正由 Heretic 任務寫入，無法重新命名"
    active_jobs = [job for job in manager.jobs.values() if job.status in ("queued", "running")]
    if any(local_output_name(job.request.get("model")) == old for job in active_jobs):
        return "Heretic 任務正以此模型為來源模型，無法重新命名"
    task = lora_manager.current
    merging = task is not None and task.status in ("queued", "running") and task.operation == "merge"
    if merging and task.output_name == old:
        return "此模型正由 LoRA 合併寫入，無法重新命名"
    if merging and task.base_model == old:
        return "LoRA 合併正以此模型為基底，無法重新命名"
    item = ollama_manager.current
    importing = item is not None and item.status in ("queued", "running")
    if importing and item.output_name == old:
        return "此模型正在匯入 Ollama，無法重新命名"
    if importing and item.include_mtp and old in ollama_manager.mtp_base_outputs(item.output_name):
        return "Ollama 匯入任務可能從此模型帶入 MTP head，請等匯入結束後再重新命名"
    if hf_upload_manager.reading(old):
        return HF_UPLOAD_READING
    run = eval_manager.active()
    if run is not None and run.backend != "ollama" and (
        run.model_source == old or Path(run.model_path).resolve() == (OUTPUT_DIR / old).resolve()
    ):
        return "評測任務正在使用此模型，無法重新命名"
    # Tasks that will create a folder of the new name.
    if manager.output_in_use(new):
        return f"「{new}」是執行中 Heretic 任務的輸出名稱，請換一個名稱"
    if merging and task.output_name == new:
        return f"「{new}」是執行中 LoRA 合併的輸出名稱，請換一個名稱"
    if importing and item.output_name == new:
        return f"「{new}」是執行中 Ollama 匯入任務的下載目標，請換一個名稱"
    return None


def write_record(path: Path, text: str) -> None:
    """Replace a record file atomically, keeping its modification time.

    The LoRA and upload managers take the newest task.json as their latest
    task after a restart, so a rewritten old record must not become it.
    """
    try:
        stat = path.stat()
    except FileNotFoundError:
        stat = None
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        if stat is not None:
            os.utime(temporary, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _set_fields(target, values: dict) -> None:
    for key, value in values.items():
        setattr(target, key, value)


@dataclass
class RecordRewrite:
    """One record file a rename rewrites, with the object in memory that mirrors it."""

    path: Path
    before: str
    after: str
    # Update and restore the in-memory copy (a job, the managers' latest task).
    apply: Callable[[], None] | None = None
    revert: Callable[[], None] | None = None
    # A job's config.toml goes with its job.json and is not counted apart.
    counted: bool = True


def _record_json(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, indent=2)


def job_record_rewrites(old: str, new: str, stamp: str) -> list[RecordRewrite]:
    """Jobs whose output is old, or that loaded old as their model."""
    rewrites = []
    for job in manager.jobs.values():
        # A job whose output was deleted keeps the name it had.
        moves_output = not job.output_deleted and Path(job.output_directory).name == old
        moves_source = local_output_name(job.request.get("model")) == old
        if not (moves_output or moves_source):
            continue
        changes: dict = {}
        if moves_output:
            # Only the last component: the path may be the container's /outputs/<name>.
            changes["output_directory"] = str(Path(job.output_directory).with_name(new))
            changes["output_renamed_at"] = stamp
        if moves_source:
            model = str(Path(job.request["model"].strip()).with_name(new))
            changes["request"] = {**job.request, "model": model}
        original = {key: getattr(job, key) for key in changes}
        rewrites.append(
            RecordRewrite(
                manager._job_dir(job.id) / "job.json",
                before=_record_json(asdict(job)),
                after=_record_json({**asdict(job), **changes}),
                apply=partial(_set_fields, job, changes),
                revert=partial(_set_fields, job, original),
            )
        )
        if job.status != "failed":
            continue
        # A retry runs the config.toml the job was created with again.
        config_path = manager._job_dir(job.id) / "config.toml"
        try:
            config = config_path.read_text(encoding="utf-8")
        except OSError:
            continue
        lines = config.split("\n")
        replaced = {}
        if moves_output:
            replaced[f"save_directory = {toml_string(job.output_directory)}"] = (
                f"save_directory = {toml_string(changes['output_directory'])}"
            )
        if moves_source:
            replaced[f"model = {toml_string(job.request['model'])}"] = (
                f"model = {toml_string(changes['request']['model'])}"
            )
        updated = [replaced.get(line, line) for line in lines]
        if updated != lines:
            rewrites.append(RecordRewrite(config_path, config, "\n".join(updated), counted=False))
    return rewrites


def task_record_rewrites(
    tasks_dir: Path, current, changes_for: Callable[[dict], dict]
) -> list[RecordRewrite]:
    """The task.json files under tasks_dir that changes_for has changes for."""
    rewrites = []
    for path in sorted(tasks_dir.glob("*/task.json")):
        try:
            before = path.read_text(encoding="utf-8")
            record = json.loads(before)
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        changes = changes_for(record)
        if not changes:
            continue
        rewrite = RecordRewrite(path, before=before, after=_record_json({**record, **changes}))
        if current is not None and current.id == record.get("id"):
            rewrite.apply = partial(_set_fields, current, changes)
            rewrite.revert = partial(_set_fields, current, {key: getattr(current, key) for key in changes})
        rewrites.append(rewrite)
    return rewrites


def lora_record_changes(record: dict, old: str, new: str, stamp: str) -> dict:
    """A merge that wrote old, or used old as its base (a bare name is an output)."""
    if record.get("operation") != "merge":
        return {}
    changes: dict = {}
    if record.get("output_name") == old:
        changes.update(output_name=new, output_renamed_at=stamp)
    if record.get("base_model") == old:
        changes["base_model"] = new
    return changes


def upload_record_changes(record: dict, old: str, new: str, stamp: str, gguf_names: dict[str, str]) -> dict:
    """An upload of old: what a new upload suggests and what a retry selects follow the name."""
    if record.get("output_name") != old:
        return {}
    changes: dict = {"output_name": new, "output_renamed_at": stamp}
    files = record.get("gguf_files")
    if isinstance(files, list):
        renamed = [gguf_names.get(path, path) if isinstance(path, str) else path for path in files]
        if renamed != files:
            changes["gguf_files"] = renamed
    return changes


def move_output(old: str, new: str) -> dict:
    """Rename outputs/<old> and everything keyed by its name, or nothing at all.

    Everything is checked before anything changes; a step that fails undoes
    the ones before it, in reverse order.
    """
    source, target = OUTPUT_DIR / old, OUTPUT_DIR / new
    gguf_source = OUTPUT_DIR / GGUF_OUTPUT_DIR_NAME / old
    gguf_target = OUTPUT_DIR / GGUF_OUTPUT_DIR_NAME / new
    gguf_names = renamed_gguf_artifacts(old, new)
    moves_gguf = gguf_source.is_dir() and not gguf_source.is_symlink()
    file_renames: list[tuple[str, str]] = []
    if moves_gguf:
        try:
            present = {path.name for path in gguf_source.iterdir()}
            file_renames = sorted(
                (name, gguf_names[name])
                for name in present
                if name in gguf_names and (gguf_source / name).is_file()
            )
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"無法讀取 outputs/{GGUF_OUTPUT_DIR_NAME}/{old}/（{exc}），沒有做任何變更",
            ) from exc
        renamed = {name for name, _ in file_renames}
        for _, name in file_renames:
            if name in present and name not in renamed:
                raise HTTPException(
                    status_code=409,
                    detail=f"outputs/{GGUF_OUTPUT_DIR_NAME}/{old}/ 裡已有 {name}，重新命名會覆寫它；"
                    "請換一個名稱，或先移除這個檔案",
                )
    stamp = utc_now()
    rewrites = [
        *job_record_rewrites(old, new, stamp),
        *task_record_rewrites(
            lora_manager.tasks_dir, lora_manager.current,
            lambda record: lora_record_changes(record, old, new, stamp),
        ),
        *task_record_rewrites(
            hf_upload_manager.tasks_dir, hf_upload_manager.current,
            lambda record: upload_record_changes(record, old, new, stamp, gguf_names),
        ),
    ]

    undo: list[Callable[[], None]] = []
    try:
        # Same file system, so these are renames of a directory entry: a
        # model of a hundred gigabytes moves as fast as an empty folder.
        os.rename(source, target)
        undo.append(partial(os.rename, target, source))
        if moves_gguf:
            os.rename(gguf_source, gguf_target)
            undo.append(partial(os.rename, gguf_target, gguf_source))
            # In two steps, so one file can take a name another is giving up
            # (renaming "a" to "a-MTP" turns a-BF16 into a-MTP-BF16, which
            # was the MTP conversion of "a" until then).
            parked = []
            token = uuid.uuid4().hex[:12]
            for index, (before, after) in enumerate(file_renames):
                temporary = gguf_target / f".rename-{token}-{index}"
                os.rename(gguf_target / before, temporary)
                undo.append(partial(os.rename, temporary, gguf_target / before))
                parked.append((temporary, gguf_target / after))
            for temporary, destination in parked:
                os.rename(temporary, destination)
                undo.append(partial(os.rename, destination, temporary))
        for rewrite in rewrites:
            if rewrite.apply is not None:
                rewrite.apply()
                undo.append(rewrite.revert)
            write_record(rewrite.path, rewrite.after)
            undo.append(partial(write_record, rewrite.path, rewrite.before))
    except OSError as exc:
        problems = []
        for action in reversed(undo):
            try:
                action()
            except OSError as undo_exc:
                problems.append(str(undo_exc))
        if problems:
            detail = (
                f"重新命名途中失敗（{exc}），而且無法完全復原（{'；'.join(problems)}）。"
                f"請檢查 outputs/{old}、outputs/{new} 與資料目錄中的任務紀錄。"
            )
        else:
            detail = f"重新命名途中失敗（{exc}），已全部復原為「{old}」。"
        raise HTTPException(status_code=500, detail=detail) from exc
    return {
        "output_name": old,
        "new_name": new,
        "gguf_renamed": moves_gguf,
        "gguf_files_renamed": len(file_renames),
        "records_updated": sum(rewrite.counted for rewrite in rewrites),
    }


def editable_output(output_name: str) -> Path:
    source = OUTPUT_DIR / output_name
    try:
        if (not output_name.startswith(".") and source.name == output_name and not source.is_symlink()
                and source.resolve().parent == OUTPUT_DIR.resolve() and complete_safetensors_directory(source)):
            return source
    except (OSError, ValueError):
        pass
    raise HTTPException(status_code=404, detail="找不到完整 output 模型")


@app.get("/api/outputs/{output_name}/system-prompt")
def get_output_prompt(output_name: str):
    with output_change_lock:
        try:
            return output_prompt(editable_output(output_name))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.put("/api/outputs/{output_name}/system-prompt")
def save_output_prompt(output_name: str, request: PromptEdit):
    with (output_change_lock, hf_upload_manager.lock, manager.lock, lora_manager.lock,
          ollama_manager.lock, eval_manager.lock):
        check_copy_reservation("output", output_name)
        directory = editable_output(output_name)
        conflict = output_rename_conflict(output_name, output_name)
        if conflict:
            raise HTTPException(status_code=409, detail=conflict.replace("重新命名", "編輯提示詞"))
        try:
            return edit_output_prompt(directory, request)
        except PromptChanged as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/outputs/{output_name}/rename")
def rename_output(output_name: str, request: OutputRenameRequest):
    return change_output(output_name, request.new_name, copying=False)


@app.post("/api/outputs/{output_name}/copy", status_code=202)
def start_output_copy(output_name: str, request: OutputRenameRequest):
    return change_output(output_name, request.new_name, copying=True)


def publish_output_copy(job: CopyJob, staged: Path):
    # No task locks are held during the long file reads and writes.
    with output_change_lock, manager.lock, lora_manager.lock, ollama_manager.lock:
        model_copies.begin_writing(job, "publishing")
        dest = OUTPUT_DIR / job.new_name
        writers = (lora_manager.current, ollama_manager.current)
        if (os.path.lexists(dest) or os.path.lexists(OUTPUT_DIR / GGUF_OUTPUT_DIR_NAME / job.new_name)
                or manager.output_in_use(job.new_name)
                or any(t and t.status in ("queued", "running") and t.output_name == job.new_name for t in writers)):
            raise RuntimeError("目的名稱已被使用，沒有覆蓋既有模型")
        staged.rename(dest)


def change_output(output_name: str, new_name: str, *, copying: bool):
    new_name = new_name.strip()
    if not OUTPUT_RENAME_PATTERN.fullmatch(new_name):
        raise HTTPException(
            status_code=400,
            detail="新名稱只能使用英文字母、數字、點、底線與連字號，長度 1 到 120 字元，且不能以點開頭",
        )
    if new_name == output_name:
        raise HTTPException(status_code=400, detail="新名稱與目前的名稱相同")
    # Held from the checks through the rename, so no task can start on the old
    # name (or create the new one) in between. The order matches the one
    # existing code nests them in: an upload's start asks the job manager
    # whether a job writes the output while holding its own lock.
    with (
        output_change_lock,
        hf_upload_manager.lock,
        manager.lock,
        lora_manager.lock,
        ollama_manager.lock,
        eval_manager.lock,
    ):
        check_copy_reservation("output", output_name, new_name)
        editable_output(output_name)
        conflict = output_rename_conflict(output_name, new_name)
        if conflict:
            raise HTTPException(status_code=409, detail=conflict.replace("重新命名", "複製") if copying else conflict)
        if os.path.lexists(OUTPUT_DIR / new_name):
            raise HTTPException(
                status_code=409, detail=f"outputs/ 裡已有名為「{new_name}」的檔案或資料夾，請換一個名稱"
            )
        if os.path.lexists(OUTPUT_DIR / GGUF_OUTPUT_DIR_NAME / new_name):
            raise HTTPException(
                status_code=409,
                detail=f"outputs/{GGUF_OUTPUT_DIR_NAME}/ 裡已有名為「{new_name}」的資料夾，請換一個名稱",
            )
        if copying:
            try:
                return model_copies.start(
                    CopyJob("output", output_name, new_name),
                    lambda job: copy_output(job, OUTPUT_DIR, publish_output_copy),
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return move_output(output_name, new_name)


@app.get("/api/settings")
def get_settings():
    return settings_store.get()


@app.put("/api/settings")
def update_settings(request: UISettingsRequest):
    return settings_store.save(request)


@app.get("/api/settings/network")
def get_network_settings():
    return transfer_limit.status()


@app.put("/api/settings/network")
def update_network_settings(request: NetworkLimitSettings):
    # Switching off and storing limits always works; only switching on needs
    # a deployment without a proxy of its own.
    if request.enabled and transfer_limit.unavailable_reason is not None:
        raise HTTPException(status_code=409, detail=transfer_limit.unavailable_reason)
    try:
        return transfer_limit.update(request)
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=500, detail=f"無法套用傳輸限速設定：{exc}") from exc


def ensure_heretic_version_idle() -> None:
    if any(job.status in ("queued", "running") for job in manager.list()):
        raise HTTPException(status_code=409, detail="Heretic 任務執行中，無法切換版本")


def resolve_version_manager(channel: str) -> HereticVersionManager:
    manager = heretic_version_managers.get(channel)
    if manager is None:
        raise HTTPException(status_code=404, detail=f"未知的 Heretic channel：{channel}")
    return manager


@app.get("/api/heretic/version")
def get_heretic_version(check_remote: bool = False, channel: str = "master"):
    manager = resolve_version_manager(channel)
    try:
        return manager.status(check_remote=check_remote)
    except RuntimeError as exc:
        raise HTTPException(status_code=502 if check_remote else 409, detail=str(exc)) from exc


@app.post("/api/heretic/version/update")
def update_heretic_version(request: HereticVersionActionRequest):
    if request.confirmation != "UPDATE":
        raise HTTPException(status_code=400, detail="更新確認值不正確")
    manager = resolve_version_manager(request.channel)
    ensure_heretic_version_idle()
    try:
        return manager.update()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/heretic/version/rollback")
def rollback_heretic_version(request: HereticVersionActionRequest):
    if request.confirmation != "ROLLBACK":
        raise HTTPException(status_code=400, detail="退版確認值不正確")
    manager = resolve_version_manager(request.channel)
    ensure_heretic_version_idle()
    try:
        return manager.rollback()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/loras/task/{task_id}/cancel")
def stop_merge(task_id: str):
    with lora_manager.lock:
        task = lora_manager.current
        if not task or task.operation != "merge":
            raise HTTPException(status_code=409, detail="找不到進行中的合併任務")
        try:
            lora_manager.stop.request(task, task_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"id": task_id, "requested": True}


@app.post("/api/ollama/import/{task_id}/cancel")
def stop_import(task_id: str):
    with ollama_manager.lock:
        try:
            ollama_manager.stop.request(ollama_manager.current, task_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"id": task_id, "requested": True}


@app.get("/api/outputs/busy")
def output_busy(name: str = Query(min_length=1, max_length=240)):
    if name in (".", "..") or "/" in name or "\\" in name:
        raise HTTPException(status_code=422, detail="名稱無效")
    with (output_change_lock, hf_upload_manager.lock, manager.lock, lora_manager.lock,
          ollama_manager.lock, eval_manager.lock):
        task = lora_manager.current
        adapter = task and task.status in ("queued", "running") and task.lora_name == name
        copy = model_copies.active("output")
        return {"busy": bool(adapter or (copy and name in (copy.name, copy.new_name)) or output_rename_conflict(name, name))}


@app.get("/api/ollama/import")
def get_ollama_import():
    return ollama_manager.get()


@app.post("/api/ollama/import", status_code=202)
def create_ollama_import(request: OllamaImportRequest):
    check_copy_reservation("ollama", request.model_name)
    check_copy_reservation("output", request.output_name)
    # The import writes into outputs/.gguf/<name>/ and can delete a BF16 GGUF there.
    if hf_upload_manager.reading(request.output_name, "gguf"):
        raise HTTPException(status_code=409, detail=HF_UPLOAD_READING)
    try:
        return asdict(
            ollama_manager.start(
                request.output_name,
                request.model_name,
                request.base_url,
                request.quantize,
                request.modelfile,
                request.import_format,
                request.keep_intermediate,
                use_saved_system=request.use_saved_system,
                attach_projector=request.attach_projector,
                include_mtp=request.include_mtp,
                # Only a base model download for the MTP head needs the token.
                hf_token=hf_token_store.get() if request.include_mtp else None,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/ollama/import/hf", status_code=202)
def create_ollama_hf_import(request: OllamaHFImportRequest):
    check_copy_reservation("ollama", request.model_name)
    check_copy_reservation("output", request.repo_id.replace("/", "--"))
    # It downloads into outputs/<org>--<repo>/ (or its .gguf/ folder).
    if hf_upload_manager.reading(request.repo_id.replace("/", "--")):
        raise HTTPException(status_code=409, detail=HF_UPLOAD_READING)
    try:
        return asdict(
            ollama_manager.start_from_hf(
                request.repo_id,
                request.revision,
                request.model_name,
                request.base_url,
                request.quantize,
                request.modelfile,
                request.import_format,
                request.keep_intermediate,
                hf_token_store.get(),
                request.gguf_file,
                attach_projector=request.attach_projector,
                include_mtp=request.include_mtp,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RepoListingError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/loras")
def list_loras():
    items = lora_manager.list()
    outputs = {output["name"]: output for output in ollama_manager.list_outputs()}
    for item in items:
        if item.get("format") != "safetensors":
            continue
        suggested = suggest_merge_base(item.get("base_model"), list(outputs))
        item["suggested_base"] = suggested
        architectures = outputs[suggested]["architectures"] if suggested else []
        # None means "no local base found, support unknown" — the UI only
        # nudges toward merging when this is definitively False. An adapter
        # with an expert ablation is only complete once merged, whatever the
        # architecture.
        item["ollama_adapter_supported"] = (
            False if item.get("expert_ablation")
            else adapter_supported_by_ollama(architectures) if architectures else None
        )
    return items


@app.post("/api/loras/download", status_code=202)
def download_lora(request: LoRADownloadRequest):
    token = request.hf_token or hf_token_store.get()
    if request.hf_token:
        hf_token_store.save(request.hf_token)
    try:
        return asdict(
            lora_manager.start_download(
                request.repo_id, request.revision or "main", request.name,
                token, request.filename,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/loras/task")
def get_lora_task():
    return lora_manager.get_task()


@app.post("/api/loras/import", status_code=202)
def import_lora(request: LoRAImportRequest):
    check_copy_reservation("ollama", request.model_name)
    try:
        return asdict(
            lora_manager.start_import(
                request.lora_name, request.model_name, request.base_model, request.base_url
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/loras/merge/prompt")
def get_merge_prompt(base_output: str = Query(min_length=1, max_length=500, pattern=r"^[a-zA-Z0-9._/:-]+$")):
    try:
        return preview_merge_prompt(base_output, OUTPUT_DIR, MODELS_DIR, hf_token_store.get())
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/loras/merge", status_code=202)
def merge_lora(request: LoRAMergeRequest):
    check_copy_reservation("output", request.output_name)
    if any(job.status in ("queued", "running") for job in manager.list()):
        raise HTTPException(status_code=409, detail="Heretic 任務執行中，合併需要大量 RAM，請稍後再試")
    try:
        return asdict(
            lora_manager.start_merge(
                request.lora_name, request.base_output, request.output_name,
                OUTPUT_DIR, MODELS_DIR, hf_token_store.get(),
                source=request.lora_source,
                lora_alpha=request.lora_alpha,
                prompt=request.prompt,
                # Such an adapter comes with an expert ablation only when its
                # trial ablated the routed experts, and never from ARA, but its
                # model is merged by rewriting the weight files either way.
                strategy="patch"
                if request.lora_source == "outputs" and manager.output_from_low_vram_moe(request.lora_name)
                else "auto",
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/loras/{lora_name}")
def delete_lora(lora_name: str, source: str = "library"):
    if source not in ("library", "outputs"):
        raise HTTPException(status_code=400, detail="無效的 LoRA 來源")
    # An adapter in outputs is a heretic job artifact, so the running job keeps
    # its claim on it and the job card has to learn that it is gone.
    if source == "outputs":
        check_copy_reservation("output", lora_name)
    if source == "outputs" and manager.output_in_use(lora_name):
        raise HTTPException(status_code=409, detail="此 adapter 正由 Heretic 任務使用，無法刪除")
    if source == "outputs" and hf_upload_manager.reading(lora_name, "output"):
        raise HTTPException(status_code=409, detail=HF_UPLOAD_READING)
    try:
        result = lora_manager.delete(lora_name, source=source)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if source == "outputs":
        manager.mark_output_deleted(lora_name)
    return result


@app.get("/api/evals")
def list_evals():
    return {
        "preset_tasks": PRESET_TASKS,
        "preset_tasks_ollama": PRESET_TASKS_OLLAMA,
        "runs": eval_manager.list(),
    }


@app.post("/api/evals", status_code=202)
def create_eval(request: EvalRequest):
    # A remote-Ollama eval does its inference elsewhere, so it may run
    # alongside a Heretic job; anything hitting the local GPU may not.
    request_needs_local_gpu = request.backend != "ollama" or ollama_url_is_local(request.base_url)
    if request_needs_local_gpu and any(
        job.status in ("queued", "running") for job in manager.list()
    ):
        raise HTTPException(status_code=409, detail="Heretic 任務執行中，GPU 使用中，請稍後再試")
    try:
        tasks = parse_task_list(request.tasks)
        return asdict(
            eval_manager.start(
                request.model_source, tasks, request.num_fewshot, request.limit,
                request.batch_size, request.quantization, hf_token_store.get(),
                backend=request.backend, base_url=request.base_url,
                max_gen_toks=request.max_gen_toks,
                num_concurrent=request.num_concurrent, max_retries=request.max_retries,
                log_samples=request.log_samples, use_cache=request.use_cache,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/ollama/models")
def list_ollama_models(base_url: str | None = Query(default=None, max_length=500)):
    url = (base_url or OLLAMA_BASE_URL).strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Ollama API 位址必須以 http:// 或 https:// 開頭")
    try:
        # Short timeout: this backs an interactive dropdown, unlike the import
        # workers whose day-long default covers blob uploads.
        items = OllamaClient(url, timeout=10).tags().get("models", [])
        names = sorted({
            str(item.get("name") or item.get("model"))
            for item in items
            if isinstance(item, dict) and (item.get("name") or item.get("model"))
        })
        return {"models": names}
    except (RuntimeError, ValueError, OSError) as exc:
        raise HTTPException(status_code=502, detail=f"無法取得 Ollama 模型清單：{exc}") from exc


def ollama_models_in_use() -> dict[str, str]:
    """Ollama model names a running WebUI task is creating or reading, by name
    alone: the task's Ollama address may be another spelling of the same server.

    Reads the managers' current tasks without their locks: this runs on the
    event loop, which must not wait for a manager writing its log.
    """
    names: dict[str, str] = {}
    copying = model_copies.active("ollama")
    if copying:
        names[copying.name] = names[copying.new_name] = "此模型名稱正由複製任務使用"
    item = ollama_manager.current
    if item is not None and item.status in ("queued", "running") and item.model_name:
        names[item.model_name] = f"Ollama 匯入任務正在建立此模型（{item.model_name}）"
    for run in list(eval_manager.runs.values()):
        if run.status in ("queued", "running") and run.backend == "ollama" and run.model_path:
            names[run.model_path] = f"評測任務正在使用此模型（{run.model_path}）"
    task = lora_manager.current
    if task is not None and task.status in ("queued", "running") and task.operation == "import":
        if task.base_model:
            names[task.base_model] = f"LoRA 匯入任務以此模型為基底（{task.base_model}）"
        if task.model_name:
            names[task.model_name] = f"LoRA 匯入任務正在建立此模型（{task.model_name}）"
    # The source and target of a push to ollama.com, and the model a load is
    # for (both defined further down); another task's claim on the same name
    # is kept, so the push and the load still see it.
    for name, reason in ollama_push_service.in_use().items():
        names.setdefault(name, reason)
    for name, reason in ollama_load_service.in_use().items():
        names.setdefault(name, reason)
    return names


def gpu_jobs_running() -> list[str]:
    """The WebUI's own tasks that use this machine's GPU, for the load guard:
    Heretic jobs (each needs the GPU for its whole run) and an evaluation on
    the local GPU. A LoRA merge runs on the CPU."""
    reasons = []
    for job in manager.list():
        if job.status in ("queued", "running"):
            state = "執行中" if job.status == "running" else "排隊中"
            reasons.append(f"Heretic 任務 {Path(job.output_directory).name}（{state}）")
    run = eval_manager.active()
    if run is not None and run.uses_local_gpu():
        reasons.append(f"評測任務（{run.model_path}）")
    return reasons


# The model manager on the Ollama page. Its endpoints are async and await
# their worker threads, so a slow or unreachable Ollama holds none of the
# threads the synchronous endpoints run on (see app/ollama_models.py).
ollama_model_service = OllamaModelService(OLLAMA_BASE_URL, in_use=ollama_models_in_use)


@app.get("/api/ollama/manager/models")
async def list_ollama_manager_models(base_url: str | None = Query(default=None, max_length=500)):
    try:
        result = await ollama_model_service.list_models(base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result.get("status") == "ok":
        # Only lookup tables already known: no model file is read for the list.
        await ollama_load_service.annotate_models(result.get("models") or [])
    return result


@app.get("/api/ollama/manager/model")
async def show_ollama_manager_model(
    name: str = Query(min_length=1, max_length=500),
    base_url: str | None = Query(default=None, max_length=500),
):
    try:
        result = await ollama_model_service.show_model(base_url, name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result.get("status") == "ok":
        # The model file's header and an estimate of whether its lookup table is in memory.
        result["lookup_table"] = await ollama_load_service.lookup_table_async(name, result.get("blob_digests"))
    return result


@app.delete("/api/ollama/manager/model")
async def delete_ollama_manager_model(
    name: str = Query(min_length=1, max_length=500),
    base_url: str | None = Query(default=None, max_length=500),
):
    try:
        status_code, body = await ollama_model_service.delete_model(base_url, name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(body, status_code=status_code)


class OllamaRenameRequest(BaseModel):
    name: str = Field(min_length=1, max_length=500)
    new_name: str = Field(min_length=1, max_length=500)
    base_url: str | None = Field(default=None, max_length=500)


class OllamaCopyRequest(OllamaRenameRequest):
    prompt: PromptEdit | None = None


def local_ollama_store(base_url: str | None) -> Path:
    # Never transmit files from the local mount to a user-supplied server.
    if ollama_model_service.target(base_url).address != ollama_model_service.target(None).address:
        raise ValueError("獨立複製只支援已掛載模型目錄的預設 Ollama 伺服器")
    folder = ollama_load_service.models_dir
    if not folder or not (Path(folder) / "blobs").is_dir():
        raise ValueError("請先掛載 Ollama 的 models 目錄並設定 OLLAMA_MODELS_DIR")
    return Path(folder)


@app.get("/api/ollama/manager/model/system-prompt")
def get_ollama_prompt(name: str = Query(min_length=1, max_length=500),
                      digest: str = Query(pattern=r"^(?:sha256:)?[0-9a-f]{64}$"),
                      base_url: str | None = Query(default=None, max_length=500)):
    try:
        return ollama_prompt(local_ollama_store(base_url), validate_model_name(name), digest)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ollama/manager/model/copy", status_code=202)
def copy_ollama_manager_model(request: OllamaCopyRequest):
    try:
        folder = local_ollama_store(request.base_url)
        name = validate_model_name(request.name)
        new_name = validate_new_model_name(request.new_name)
        if copy_key(name) == copy_key(new_name):
            raise ValueError("新名稱與目前名稱相同")
        for used, reason in ollama_models_in_use().items():
            if copy_key(used) in (copy_key(name), copy_key(new_name)):
                raise HTTPException(status_code=409, detail=reason)
        client = OllamaClient(ollama_model_service.default_base_url, timeout=120)
        return model_copies.start(
            CopyJob("ollama", name, new_name),
            lambda job: copy_ollama(job, folder, client, model_copies, request.prompt),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/ollama/manager/model/rename")
async def rename_ollama_manager_model(request: OllamaRenameRequest):
    try:
        status_code, body = await ollama_model_service.rename_model(
            request.base_url, request.name, request.new_name
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(body, status_code=status_code)


# Loading a model into the GPU, after reading its lookup table into the page
# cache, and unloading it (app/ollama_warm.py). The setting is kept beside the
# UI settings.
ollama_load_service = OllamaLoadService(
    OLLAMA_BASE_URL,
    cache_path=OLLAMA_GGUF_HEADER_FILE,
    load_preread=lambda: settings_store.get_value(PREREAD_SETTING),
    save_preread=lambda value: settings_store.set_value(PREREAD_SETTING, value),
    gpu_busy=gpu_jobs_running,
    in_use=ollama_models_in_use,
)


@app.get("/api/ollama/manager/load")
def get_ollama_loads():
    return ollama_load_service.status()


@app.put("/api/ollama/manager/load/settings")
def update_ollama_load_settings(request: PrereadSettingRequest):
    try:
        return ollama_load_service.set_preread(request.preread)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"無法儲存設定：{exc}") from exc


@app.post("/api/ollama/manager/load", status_code=202)
def start_ollama_load(request: OllamaLoadRequest):
    try:
        task = ollama_load_service.start(
            request.name, request.base_url, num_ctx=request.num_ctx,
            keep_alive=request.keep_alive, confirm_gpu=request.confirm_gpu,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LoadRefused as exc:
        return JSONResponse(exc.body(), status_code=exc.status_code)
    return {"task": task}


@app.get("/api/ollama/manager/load/{task_id}")
def get_ollama_load(task_id: str):
    try:
        return {"task": ollama_load_service.snapshot(task_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到這個載入工作") from exc


@app.post("/api/ollama/manager/load/{task_id}/cancel")
def cancel_ollama_load(task_id: str):
    try:
        return {"task": ollama_load_service.cancel(task_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到這個載入工作") from exc
    except LoadRefused as exc:
        return JSONResponse(exc.body(), status_code=exc.status_code)


@app.delete("/api/ollama/manager/load/{task_id}")
def dismiss_ollama_load(task_id: str):
    try:
        ollama_load_service.dismiss(task_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到這個載入工作") from exc
    except LoadRefused as exc:
        return JSONResponse(exc.body(), status_code=exc.status_code)
    return {"status": "ok"}


@app.post("/api/ollama/manager/unload")
async def unload_ollama_model(request: OllamaUnloadRequest):
    try:
        status_code, body = await ollama_load_service.unload(request.base_url, request.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(body, status_code=status_code)


# Pushing a model from the Ollama server to ollama.com (app/ollama_push.py).
# The last namespace used is kept beside the UI settings for the form.
ollama_push_service = OllamaPushService(
    OLLAMA_BASE_URL,
    in_use=ollama_models_in_use,
    load_namespace=lambda: settings_store.get_value(NAMESPACE_SETTING),
    save_namespace=lambda value: settings_store.set_value(NAMESPACE_SETTING, value),
)


@app.get("/api/ollama/push")
def get_ollama_push():
    return ollama_push_service.status()


@app.get("/api/ollama/push/account")
async def get_ollama_push_account(base_url: str | None = Query(default=None, max_length=500)):
    try:
        return await ollama_push_service.account(base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ollama/push", status_code=202)
def start_ollama_push(request: OllamaPushRequest):
    try:
        task = ollama_push_service.start(
            request.source, request.target, request.base_url,
            replace_existing=request.replace_existing,
            ignore_namespace_mismatch=request.ignore_namespace_mismatch,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PushRefused as exc:
        return JSONResponse({"status": exc.status, "detail": exc.message}, status_code=exc.status_code)
    return {"task": task}


@app.post("/api/ollama/push/cancel")
def cancel_ollama_push():
    try:
        return {"task": ollama_push_service.cancel()}
    except PushRefused as exc:
        return JSONResponse({"status": exc.status, "detail": exc.message}, status_code=exc.status_code)


@app.post("/api/ollama/push/remove-copy")
async def remove_ollama_push_copy():
    status_code, body = await ollama_push_service.remove_copy()
    return JSONResponse(body, status_code=status_code)


@app.get("/api/evals/task")
def get_eval_task():
    return eval_manager.get_task()


@app.post("/api/evals/cancel")
async def cancel_eval():
    try:
        run = await asyncio.to_thread(eval_manager.cancel)
        return asdict(run)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/evals/{run_id}")
def delete_eval(run_id: str):
    try:
        return eval_manager.delete(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/hf/dataset/configs")
def get_dataset_configs(repo_id: str = Query(min_length=3, max_length=200)):
    repo_id = repo_id.strip()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
        raise HTTPException(status_code=400, detail="Hugging Face dataset ID 格式應為 organization/repository")
    try:
        return list_dataset_configs(repo_id, hf_token_store.get())
    except Exception as exc:  # noqa: BLE001 - surface any hub/network error to the UI
        raise HTTPException(status_code=502, detail=f"無法取得 dataset config：{exc}") from exc


@app.get("/api/hf/gguf/files")
def get_repo_gguf_files(
    repo_id: str = Query(min_length=3, max_length=200),
    revision: str = Query(default="main", min_length=1, max_length=200),
):
    repo_id = repo_id.strip()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
        raise HTTPException(status_code=400, detail="Hugging Face repo ID 格式應為 organization/repository")
    # Split sets come back as one entry each (named after the first part) and
    # projectors/adapters are labelled and listed last; see repo_gguf_entries.
    try:
        return {"files": list_repo_gguf_files(repo_id, revision.strip() or "main", hf_token_store.get())}
    except RepoListingError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface any hub/network error to the UI
        raise HTTPException(status_code=502, detail=f"無法取得 GGUF 檔案清單：{exc}") from exc


@app.get("/api/hf/mtp")
def get_repo_mtp_status(
    repo_id: str = Query(min_length=3, max_length=200),
    revision: str = Query(default="main", min_length=1, max_length=200),
):
    """Whether importing this repo's Safetensors can bring in the MTP head, for the form.

    Reads the repo's config, index and model card (and its base model's
    config and index), never weights; a hub error comes back as the reason.
    """
    repo_id = repo_id.strip()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
        raise HTTPException(status_code=400, detail="Hugging Face repo ID 格式應為 organization/repository")
    return ollama_manager.repo_mtp_status(repo_id, revision.strip() or "main", hf_token_store.get())


# Uploading a stored model to Hugging Face (app/hf_upload.py). Errors carry a
# code next to the zh-TW detail, so the form can react to a missing token.
def hf_upload_failure(exc: HFUploadError) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content={"detail": exc.message, "code": exc.code})


def hf_upload_token(request: HFUploadRequest):
    """The token to use, and how to store a typed one once Hugging Face accepted it."""
    if request.hf_token:
        token = request.hf_token
        return token, lambda: hf_token_store.save(token)
    return hf_token_store.get(), None


@app.get("/api/hf/upload/sources")
def get_hf_upload_sources():
    return {**hf_upload_manager.sources(), "token_saved": hf_token_store.get() is not None}


@app.post("/api/hf/upload/plan")
def plan_hf_upload(request: HFUploadRequest):
    token, accepted = hf_upload_token(request)
    try:
        return hf_upload_manager.plan(request, token, accepted).public
    except HFUploadError as exc:
        return hf_upload_failure(exc)


@app.post("/api/hf/upload", status_code=202)
def start_hf_upload(request: HFUploadStartRequest):
    token, accepted = hf_upload_token(request)
    try:
        hf_upload_manager.start(request, token, accepted)
    except HFUploadError as exc:
        return hf_upload_failure(exc)
    return hf_upload_manager.get()


@app.get("/api/hf/upload")
def get_hf_upload():
    return hf_upload_manager.get()


@app.post("/api/hf/upload/cancel")
def cancel_hf_upload():
    try:
        return hf_upload_manager.cancel()
    except HFUploadError as exc:
        return hf_upload_failure(exc)


@app.get("/api/jobs")
def list_jobs():
    return [asdict(job) for job in manager.list()]


def with_seed_trials(request: JobRequest) -> JobRequest:
    """Fill in the parameter sets the job's study starts with from its seed source."""
    if request.seed_source is None:
        return request
    try:
        source = manager.get(request.seed_source)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到作為起點的任務") from exc
    if (source.heretic_channel or "master") != "master" or has_pre_modifier_config(source):
        # Other parameters under the same or other names: nothing to start from.
        raise HTTPException(
            status_code=409, detail="只有 Heretic 2.x 的一般任務（master channel）可以作為起點"
        )
    if source.request.get("model") != request.model:
        # Positions and distances are in layers of the model that was searched.
        raise HTTPException(
            status_code=409,
            detail=f"起點任務的模型是 {source.request.get('model')}，與這個任務不同",
        )
    source_modifier = request_modifier(source.request)
    if source_modifier != request.modifier:
        # The two modifiers search parameters by other names, which Heretic
        # would ignore, so every seed would become a random trial.
        raise HTTPException(
            status_code=409,
            detail=(
                f"起點任務的修改方式是 {MODIFIER_LABELS.get(source_modifier, source_modifier)}，與這個任務的 "
                f"{MODIFIER_LABELS[request.modifier]} 不同，兩者搜尋的參數不一樣，無法作為起點"
            ),
        )
    # A re-export has no study of its own; it continues its source's.
    owner = source.request.get("reexport_source") or source.id
    journals = sorted((CHECKPOINT_DIR / owner).glob("*.jsonl"))
    if not journals:
        raise HTTPException(status_code=409, detail="起點任務的 checkpoint 已不存在")
    try:
        seeds = read_seed_trials(journals[0], SEED_TRIAL_LIMIT)
    except OSError as exc:
        raise HTTPException(status_code=409, detail="起點任務的 checkpoint 無法讀取") from exc
    if not seeds:
        raise HTTPException(status_code=409, detail="起點任務還沒有完成任何 trial")
    # Validated like the rest of the request: the journal is a file on disk.
    return JobRequest.model_validate({**request.model_dump(), "seed_trials": seeds})


@app.post("/api/jobs", status_code=202)
def create_job(request: JobCreateRequest):
    active_eval = eval_manager.active()
    if active_eval is not None and active_eval.uses_local_gpu():
        raise HTTPException(status_code=409, detail="評測執行中，GPU 使用中，請稍後再試")
    request = with_seed_trials(request)
    beyond = ara_seed_beyond_model(request)
    if beyond:
        raise HTTPException(status_code=409, detail=beyond)
    try:
        return asdict(manager.create(request))
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    try:
        return asdict(manager.get(job_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到任務") from exc


@app.get("/api/jobs/{job_id}/log")
def get_log(job_id: str, offset: int = Query(default=0, ge=0)):
    try:
        content, next_offset = manager.log(job_id, offset)
        return {"content": content, "next_offset": next_offset}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到任務") from exc


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    try:
        job = await asyncio.to_thread(manager.cancel, job_id)
        return asdict(job)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到任務") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/retry", status_code=202)
def retry_job(job_id: str):
    active_eval = eval_manager.active()
    if active_eval is not None and active_eval.uses_local_gpu():
        raise HTTPException(status_code=409, detail="評測執行中，GPU 使用中，請稍後再試")
    # A retried job writes into its output folder again.
    retried = manager.jobs.get(job_id)
    if retried is not None:
        check_copy_reservation("output", manager._output_dir(retried).name)
    if retried is not None and hf_upload_manager.reading(manager._output_dir(retried).name, "output"):
        raise HTTPException(status_code=409, detail=HF_UPLOAD_READING)
    try:
        return asdict(manager.retry(job_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到任務") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def reexport_job_or_error(job_id: str) -> Job:
    try:
        return manager.get(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到任務") from exc


def needs_adapter_snapshot(job: Job) -> bool:
    """Whether a trial of the job can only be re-exported from its adapter snapshot.

    Only the ara branch's ARA-LoRA mode keeps warm-start state in the process
    that ran the study. Heretic 2.x's ARA modifier starts every trial from
    zeroed adapters and an A drawn from the study's stored seed, so restoring
    a trial runs the same optimization again; use_ara_lora means nothing on a
    master job.
    """
    return job.heretic_channel == "ara" and bool(job.request.get("use_ara_lora"))


def ara_snapshot_file(job_id: str, trial_number: int) -> Path:
    return (
        CHECKPOINT_DIR
        / job_id
        / "trial_snapshots"
        / f"trial_{trial_number}"
        / "adapter_snapshot.safetensors"
    )


@app.get("/api/jobs/{job_id}/trials")
def get_job_trials(job_id: str):
    job = reexport_job_or_error(job_id)
    data = parse_trial_log(manager.log_text(job_id))
    data["exportable"] = (
        job.status == "completed" and (CHECKPOINT_DIR / job_id).is_dir()
    )
    # ARA-LoRA restores are only faithful from an adapter snapshot (patch v4);
    # re-running LBFGS in a fresh process produces a corrupt adapter.
    data["needs_snapshot"] = needs_adapter_snapshot(job)
    for entry in data["front"]:
        entry["has_snapshot"] = ara_snapshot_file(job_id, entry["trial"]).is_file()
    return data


@app.get("/api/jobs/{job_id}/trial-history")
def get_job_trial_history(job_id: str):
    """What the trial chart of a job draws; unlike /trials, every trial of it."""
    try:
        job = manager.get(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到任務") from exc
    return trial_history(manager.log_text(job_id), job.request)


@app.post("/api/jobs/{job_id}/reexport", status_code=202)
def create_job_reexport(job_id: str, request: TrialExportRequest):
    job = reexport_job_or_error(job_id)
    if job.status != "completed":
        raise HTTPException(status_code=409, detail="只有已完成的任務可以重新匯出")
    if not (CHECKPOINT_DIR / job_id).is_dir():
        raise HTTPException(status_code=409, detail="此任務的 checkpoint 已不存在，無法重新匯出")
    if has_pre_modifier_config(job):
        raise HTTPException(
            status_code=409,
            detail=(
                "此任務由 Heretic 2.x 之前的 master 版本產生，checkpoint 格式與目前 slot 不相容，"
                "無法重新匯出；請以新版重新跑最佳化。"
            ),
        )
    active_eval = eval_manager.active()
    if active_eval is not None and active_eval.uses_local_gpu():
        raise HTTPException(status_code=409, detail="評測執行中，GPU 使用中，請稍後再試")
    front = parse_trial_log(manager.log_text(job_id))["front"]
    invalid = [index for index in request.front_indices if index >= len(front)]
    if invalid:
        raise HTTPException(status_code=400, detail=f"front index 超出範圍：{invalid}")
    selections = [front[index] for index in sorted(request.front_indices)]
    if needs_adapter_snapshot(job):
        missing = [
            selection["trial"]
            for selection in selections
            if not ara_snapshot_file(job_id, selection["trial"]).is_file()
        ]
        if missing:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"trial {missing} 沒有 adapter snapshot，無法忠實匯出。"
                    "此任務是在 patch v4 之前跑的：舊流程重新匯出會重跑 LBFGS，"
                    "冷啟動會產生損壞的 adapter，已停用。請更新 ara slot 後重新跑最佳化。"
                ),
            )
    try:
        jobs = manager.create_reexports(job, selections)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"jobs": [asdict(created) for created in jobs]}
