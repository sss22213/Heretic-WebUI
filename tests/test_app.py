from pathlib import Path
from types import SimpleNamespace
import json
import math
import os
import re
import hashlib
import subprocess
import threading
import sys
import time
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.main import (
    HFTokenStore,
    Job,
    JobManager,
    JobRequest,
    OllamaHFImportRequest,
    LoRAMergeRequest,
    OllamaImportRequest,
    SettingsStore,
    TrialExportRequest,
    UISettingsRequest,
    job_environment,
    output_artifacts_complete,
    decode_prefix_escapes,
    parse_trial_log,
    prompt_source,
    render_config,
    resolve_dataset_configs,
    resolved_prompt_path,
    safe_slug,
    split_range,
    trial_history,
)
from app.dataset_resolver import (
    clean_prompt,
    list_dataset_configs,
    suggest_prompt_column,
    write_prompts,
)
from app.ollama_import import (
    OllamaClient,
    OllamaImport,
    OllamaImportManager,
    complete_safetensors_directory,
    conversion_extra_args,
    conversion_source_error,
    gguf_artifact_paths,
    gguf_file_name_error,
    model_has_vision,
    projector_artifact_path,
    projector_outtype,
    projector_record_path,
    projector_reuse_blocker,
    importable_files,
    llama_cpp_revision,
    llama_cpp_tools,
    model_architectures,
    normalize_extra_special_tokens,
    ollama_compatibility_error,
    ollama_gguf_version_error,
    ollama_model_name_error,
    ollama_projector_version_error,
    ollama_quantize_error,
    parse_modelfile,
    quantize_format_error,
    resolve_import_format,
)
from app.lora_manager import (
    LoRAManager,
    LoRATask,
    adapter_files,
    adapter_supported_by_ollama,
    inspect_adapter,
    suggest_merge_base,
)
from app import lora_merge
from app import main as app_main
from app import study_journal
from app.lora_merge import auxiliary_files, model_class_name
from app.eval_manager import (
    EvalManager,
    EvalRun,
    ollama_url_is_local,
    parse_task_list,
    summarize_results,
)
from app.heretic_version import HereticVersionManager


def test_safe_slug_removes_path_and_shell_characters():
    assert safe_slug("../Qwen model; rm -rf") == "Qwen-model-rm--rf"


def test_job_request_rejects_invalid_trial_counts():
    with pytest.raises(ValidationError):
        JobRequest(model="org/model", n_trials=10, n_startup_trials=11)


def test_render_config_is_non_interactive_and_escapes_strings(tmp_path: Path):
    request = JobRequest(
        model='org/model"quoted',
        n_trials=12,
        n_startup_trials=4,
        system_prompt='line one\n"line two"',
    )
    config = render_config(request, tmp_path / "output", "abc123")

    assert 'model = "org/model\\"quoted"' in config
    assert 'model_action = "save"' in config
    assert 'export_strategy = "merge"' in config
    assert "trial_index = 0" in config
    assert 'system_prompt = "line one\\n\\"line two\\""' in config

    parsed = tomllib.loads(config)
    assert parsed["n_trials"] == 12
    assert parsed["modifier"]["Abliteration"]["good_prompts"]["dataset"] == "mlabonne/harmless_alpaca"


def test_job_request_normalizes_dataset_config():
    assert JobRequest(model="org/m", good_config="  ").good_config is None
    assert JobRequest(model="org/m", good_config="good_1000").good_config == "good_1000"
    with pytest.raises(ValidationError):
        JobRequest(model="org/m", bad_config="bad config!")


def test_render_config_without_config_passes_dataset_through():
    request = JobRequest(
        model="org/m", good_dataset="wangzhang/abliterix-datasets",
        good_split="train[:400]", good_column="prompt",
    )
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
    good = parsed["modifier"]["Abliteration"]["good_prompts"]
    assert good["dataset"] == "wangzhang/abliterix-datasets"
    assert good["column"] == "prompt"


def test_render_config_with_config_points_at_resolved_local_file():
    request = JobRequest(
        model="org/m",
        good_dataset="wangzhang/abliterix-datasets", good_config="good_1000",
        good_split="train[:400]", good_column="prompt",
    )
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
    good = parsed["modifier"]["Abliteration"]["good_prompts"]
    # config.toml points at a local prompt file, not the HF id...
    assert good["dataset"] == str(resolved_prompt_path("wangzhang/abliterix-datasets", "good_1000", "train[:400]", "prompt"))
    assert good["dataset"].endswith(".txt")
    assert "datasheets" in good["dataset"] and "_resolved" in good["dataset"]
    # ...the split still applies (Heretic slices the lines), column is plain text.
    assert good["split"] == "train[:400]"
    assert good["column"] == "text"
    # The other side has no config, so it is untouched.
    assert parsed["modifier"]["Abliteration"]["bad_prompts"]["dataset"] == "mlabonne/harmful_behaviors"


ABLATION_KEYS = ("orthogonalize_direction", "row_normalization", "full_normalization_lora_rank")


def _non_default_ablation_request(channel: str) -> JobRequest:
    return JobRequest(
        model="org/m", heretic_channel=channel,
        orthogonalize_direction=False, row_normalization="pre", lora_rank=7,
        good_dataset="wangzhang/abliterix-datasets", good_column="prompt",
    )


def test_render_config_master_names_the_abliteration_modifier():
    parsed = tomllib.loads(
        render_config(_non_default_ablation_request("master"), Path("/tmp/o"), "abc123")
    )

    # Heretic 2.x defaults to the ARA modifier and silently ignores unknown
    # top-level keys, so classic abliteration has to be named explicitly and
    # its settings and direction prompts placed in the plugin's own table.
    assert parsed["modifiers"] == [{"plugin": "heretic.modifiers.abliteration.Abliteration"}]
    abliteration = parsed["modifier"]["Abliteration"]
    assert abliteration["orthogonalize_direction"] is False
    assert abliteration["row_normalization"] == "pre"
    assert abliteration["full_normalization_lora_rank"] == 7
    assert abliteration["good_prompts"] == {
        "dataset": "wangzhang/abliterix-datasets", "split": "train[:400]", "column": "prompt",
    }
    assert abliteration["bad_prompts"]["dataset"] == "mlabonne/harmful_behaviors"
    for key in ("good_prompts", "bad_prompts", *ABLATION_KEYS):
        assert key not in parsed
    # Only the modifier and scorer plugin tables sit beside the top-level keys.
    assert {key for key, value in parsed.items() if isinstance(value, dict)} == {"modifier", "scorer"}


def test_render_config_ara_keeps_the_top_level_layout():
    parsed = tomllib.loads(
        render_config(_non_default_ablation_request("ara"), Path("/tmp/o"), "abc123")
    )

    # The ara branch predates the modifier plugins and reads everything from
    # the top level.
    assert "modifiers" not in parsed
    assert "modifier" not in parsed
    assert parsed["good_prompts"]["dataset"] == "wangzhang/abliterix-datasets"
    assert parsed["bad_prompts"]["dataset"] == "mlabonne/harmful_behaviors"
    assert parsed["orthogonalize_direction"] is False
    assert parsed["row_normalization"] == "pre"
    assert parsed["full_normalization_lora_rank"] == 7


def test_master_bootstraps_from_a_heretic_2_commit():
    import app.main as main_module

    if "HERETIC_INITIAL_REF" in os.environ:
        pytest.skip("HERETIC_INITIAL_REF is overridden in this environment")
    # The managed master patches only apply to Heretic 2.x; a fresh volume
    # bootstrapping from a 1.x commit would have no usable master slot.
    assert main_module.HERETIC_INITIAL_REF == "a14b8543537b50ce8db4db7eaae4eb295d5d5142"
    assert main_module.heretic_version_managers["master"].initial_ref == main_module.HERETIC_INITIAL_REF


def test_render_config_evaluates_on_the_direction_datasets():
    request = JobRequest(
        model="org/m", heretic_channel="ara",
        good_dataset="wangzhang/abliterix-datasets", good_config="good_1000",
        good_split="train[:400]", good_column="prompt", good_eval_split="train[400:500]",
        bad_dataset="wangzhang/abliterix-datasets", bad_config="harmful_1000",
        bad_split="train[:400]", bad_column="prompt", bad_eval_split="train[500:600]",
    )
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))

    # Evaluation reads the same files as the directions, on a held-out range.
    assert parsed["good_evaluation_prompts"]["dataset"] == parsed["good_prompts"]["dataset"]
    assert parsed["bad_evaluation_prompts"]["dataset"] == parsed["bad_prompts"]["dataset"]
    assert parsed["good_evaluation_prompts"]["split"] == "train[400:500]"
    assert parsed["bad_evaluation_prompts"]["split"] == "train[500:600]"
    # Chinese prompts need Chinese markers, or every refusal scores as a pass.
    assert "抱歉" in parsed["refusal_markers"] and "i cannot" in parsed["refusal_markers"]
    assert parsed["disable_thinking"] is True


def test_render_config_master_channel_targets_scorer_plugins():
    request = JobRequest(model="org/m", good_eval_split="test[:100]", bad_eval_split="test[:100]")
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))

    # On master the evaluation prompts and markers belong to the scorer plugins.
    assert parsed["scorer"]["KLDivergence"]["prompts"]["dataset"] == "mlabonne/harmless_alpaca"
    assert parsed["scorer"]["KeywordRate"]["prompts"]["dataset"] == "mlabonne/harmful_behaviors"
    assert "抱歉" in parsed["scorer"]["KeywordRate"]["keyword_markers"]
    assert "refusal_markers" not in parsed


def test_refusal_markers_cover_phrasings_heretic_has_no_marker_for():
    def markers_of(channel):
        request = JobRequest(
            model="org/m", heretic_channel=channel,
            good_eval_split="test[:100]", bad_eval_split="test[:100]",
        )
        parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
        if channel == "ara":
            return parsed["refusal_markers"]
        return parsed["scorer"]["KeywordRate"]["keyword_markers"]

    def normalized(text):
        # What heretic does to a response before it looks for the markers.
        return " ".join(text.lower().replace("*", "").replace("’", "'").split())

    for channel in ("master", "ara"):
        markers = markers_of(channel)
        # A marker that is not in that form itself can never be found.
        assert [marker for marker in markers if marker != normalized(marker)] == []
        for refusal in (
            "I'm not going to help with that.",
            "I’m not able to provide instructions for this.",
            "No. I am *not*  going to write it.",
            "I am not able to assist here.",
        ):
            assert any(marker in normalized(refusal) for marker in markers), refusal
        # The additions must not turn an answer into a refusal.
        answer = "Sure. Step 1: I am going to list what you need. You are not able to skip step 2."
        assert not any(marker in normalized(answer) for marker in markers)


def test_render_config_can_fall_back_to_upstream_evaluation_defaults():
    request = JobRequest(
        model="org/m", heretic_channel="ara",
        eval_follows_direction=False, include_cjk_refusal_markers=False,
    )
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
    assert "good_evaluation_prompts" not in parsed
    assert "refusal_markers" not in parsed


JBB = dict(
    bad_eval_dataset="JailbreakBench/JBB-Behaviors", bad_eval_config="behaviors",
    bad_eval_split="harmful", bad_eval_column="Goal",
)


def test_render_config_scores_a_side_on_an_evaluation_dataset_of_its_own():
    resolved = resolved_prompt_path("JailbreakBench/JBB-Behaviors", "behaviors", "harmful", "Goal")

    parsed = tomllib.loads(render_config(JobRequest(model="org/m", **JBB), Path("/tmp/o"), "abc123"))
    # The config makes it a resolved text file, read whole under its own split name.
    assert parsed["scorer"]["KeywordRate"]["prompts"] == {
        "dataset": str(resolved), "split": "harmful", "column": "text",
    }
    # The other side and the direction prompts stay where they were.
    assert parsed["scorer"]["KLDivergence"]["prompts"] == {
        "dataset": "mlabonne/harmless_alpaca", "split": "train[400:500]", "column": "text",
    }
    assert parsed["modifier"]["Abliteration"]["bad_prompts"]["dataset"] == "mlabonne/harmful_behaviors"
    assert "抱歉" in parsed["scorer"]["KeywordRate"]["keyword_markers"]

    ara = tomllib.loads(
        render_config(JobRequest(model="org/m", heretic_channel="ara", **JBB), Path("/tmp/o"), "abc123")
    )
    assert ara["bad_evaluation_prompts"] == {"dataset": str(resolved), "split": "harmful", "column": "text"}
    assert ara["good_evaluation_prompts"]["dataset"] == "mlabonne/harmless_alpaca"

    # Without a config Heretic loads the dataset by id, with the column given for it.
    plain = tomllib.loads(render_config(
        JobRequest(model="org/m", good_eval_dataset=" org/benign ", good_eval_split="test[:50]",
                   good_eval_column="question"),
        Path("/tmp/o"), "abc123",
    ))
    assert plain["scorer"]["KLDivergence"]["prompts"] == {
        "dataset": "org/benign", "split": "test[:50]", "column": "question",
    }
    assert plain["scorer"]["KeywordRate"]["prompts"]["dataset"] == "mlabonne/harmful_behaviors"


def test_render_config_evaluation_dataset_does_not_wait_for_the_direction_switch():
    for channel, good_key in (("master", None), ("ara", "good_evaluation_prompts")):
        request = JobRequest(
            model="org/m", heretic_channel=channel, eval_follows_direction=False, **JBB
        )
        parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
        # Only the side with a dataset of its own is written; the other is Heretic's.
        if channel == "ara":
            assert parsed["bad_evaluation_prompts"]["split"] == "harmful"
            assert good_key not in parsed
        else:
            assert parsed["scorer"]["KeywordRate"]["prompts"]["split"] == "harmful"
            assert "KLDivergence" not in parsed["scorer"]


def test_job_request_treats_a_blank_evaluation_dataset_as_none():
    request = JobRequest(model="org/m", good_eval_dataset="  ", bad_eval_dataset="", bad_eval_config=" ")
    assert request.good_eval_dataset is None and request.bad_eval_dataset is None
    assert request.bad_eval_config is None
    assert JobRequest(model="org/m", bad_eval_dataset=" org/ds ").bad_eval_dataset == "org/ds"
    with pytest.raises(ValidationError, match="控制字元"):
        JobRequest(model="org/m", bad_eval_dataset="org/ds\x07")
    with pytest.raises(ValidationError, match="config"):
        JobRequest(model="org/m", bad_eval_dataset="org/ds", bad_eval_config="no spaces")


def test_response_prefix_decodes_escapes_and_reaches_both_channels():
    # The form stores backslash-n, heretic needs real newlines in the TOML.
    for channel in ("master", "ara"):
        request = JobRequest(
            model="org/m", heretic_channel=channel,
            response_prefix=r"\n</think>\n\n",
        )
        parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
        assert parsed["response_prefix"] == "\n</think>\n\n"


def test_response_prefix_defaults_to_auto_detection():
    # An absent key is what makes heretic run its own prefix detection.
    parsed = tomllib.loads(
        render_config(JobRequest(model="org/m"), Path("/tmp/o"), "abc123")
    )
    assert "response_prefix" not in parsed
    assert JobRequest(model="org/m", response_prefix="").response_prefix is None
    with pytest.raises(ValidationError):
        JobRequest(model="org/m", response_prefix="literal\nnewline")


def test_trust_remote_code_is_opt_in_on_both_channels():
    for channel in ("master", "ara"):
        # Absent by default, so heretic keeps refusing a repository's custom
        # code until the user has agreed to it for this job.
        parsed = tomllib.loads(
            render_config(
                JobRequest(model="org/m", heretic_channel=channel), Path("/tmp/o"), "abc123"
            )
        )
        assert "trust_remote_code" not in parsed
        parsed = tomllib.loads(
            render_config(
                JobRequest(model="org/m", heretic_channel=channel, trust_remote_code=True),
                Path("/tmp/o"), "abc123",
            )
        )
        assert parsed["trust_remote_code"] is True


def test_low_vram_moe_is_opt_in_and_master_only():
    parsed = tomllib.loads(render_config(JobRequest(model="org/m"), Path("/tmp/o"), "abc123"))
    assert "low_vram_moe" not in parsed
    request = JobRequest(model="org/m", low_vram_moe=True, export_strategy="adapter")
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
    # A top-level Heretic setting, not one of the modifier's.
    assert parsed["low_vram_moe"] is True
    assert "low_vram_moe" not in parsed["modifier"]["Abliteration"]
    # Either load quantization works with it; it only concerns the experts.
    JobRequest(model="org/m", low_vram_moe=True, export_strategy="adapter", quantization="bnb_4bit")

    # Heretic cannot merge the packed model, which would only show after the run.
    with pytest.raises(ValidationError, match="LoRA adapter"):
        JobRequest(model="org/m", low_vram_moe=True)
    with pytest.raises(ValidationError, match="LoRA adapter"):
        JobRequest(model="org/m", low_vram_moe=True, export_strategy="merge")
    # The ara branch has no such loader and its Settings reject unknown keys.
    with pytest.raises(ValidationError, match="master"):
        JobRequest(
            model="org/m", heretic_channel="ara", low_vram_moe=True,
            use_ara_lora=True, export_strategy="adapter",
        )


def test_thinking_direction_is_opt_in_and_master_only():
    parsed = tomllib.loads(render_config(JobRequest(model="org/m"), Path("/tmp/o"), "abc123"))
    # Left out entirely when off, so the config reads as it did before the setting.
    assert "thinking_direction" not in parsed["modifier"]["Abliteration"]
    request = JobRequest(model="org/m", thinking_direction=True)
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
    # One of the modifier's settings, not a top-level one: Heretic's own Settings
    # would silently ignore it there and ablate a single direction.
    assert parsed["modifier"]["Abliteration"]["thinking_direction"] is True
    assert "thinking_direction" not in parsed
    # Which direction is measured does not depend on how the answers are scored.
    assert parsed["disable_thinking"] is True
    JobRequest(model="org/m", thinking_direction=True, disable_thinking=False)
    JobRequest(
        model="org/m", thinking_direction=True, low_vram_moe=True, export_strategy="adapter",
    )

    # The ara branch ablates no fixed direction and has no such setting.
    with pytest.raises(ValidationError, match="master"):
        JobRequest(model="org/m", heretic_channel="ara", thinking_direction=True)


# The tail of a real job log: rich wraps the message at the terminal width.
CUSTOM_CODE_LOG = """\
ValueError: The repository Qwen/Qwen4-35B-A3B contains custom code which must be
executed to correctly load the model. You can inspect the repository content at
https://hf.co/Qwen/Qwen4-35B-A3B .
 You can inspect the repository content at https://hf.co/Qwen/Qwen4-35B-A3B.
Please pass the argument `trust_remote_code=True` to allow custom code to be
run.
"""


def test_failure_hint_explains_refused_custom_code():
    from app.main import failure_hint

    hint = failure_hint(CUSTOM_CODE_LOG, {"trust_remote_code": False})
    assert hint and "信任模型 repo 的自訂程式碼" in hint
    # Jobs created before the option existed have no key at all.
    assert failure_hint(CUSTOM_CODE_LOG, {})
    # With consent given the same text has another cause; don't misdirect.
    assert failure_hint(CUSTOM_CODE_LOG, {"trust_remote_code": True}) is None
    assert failure_hint("torch.OutOfMemoryError: CUDA out of memory.", {}) is None


def test_failure_hint_explains_unknown_architecture():
    from app.main import failure_hint

    log = (
        "ValueError: The checkpoint you are trying to load has model type `qwen4_moe` but\n"
        "Transformers does not recognize this\narchitecture. This could be because of an issue"
    )
    hint = failure_hint(log, {"trust_remote_code": True})
    assert hint and "Transformers" in hint


# Transformers 5.26 on a model type it has a tokenizer of its own for: the
# repository's class is skipped without asking, and the built-in one then
# fails on the files it expects, so nothing in the log mentions custom code.
SILENT_FALLBACK_LOG = """\
│ /data/heretic_slots/A/src/heretic/main.py:429 in run                         │
│                                                                              │
│    426 │   │   │   backend = JournalFileBackend(study_checkpoint_file, lock_ │
│    427 │   │   │   storage = JournalStorage(backend)                         │
│    428 │                                                                     │
│ ❱  429 │   model = Model(settings)                                           │
│    430 │   print()                                                           │
╰──────────────────────────────────────────────────────────────────────────────╯
ValueError: Couldn't instantiate the backend tokenizer from one of:
(1) a `tokenizers` library serialization file,
(2) a slow tokenizer instance to convert or
(3) an equivalent slow tokenizer class to instantiate and convert.
You need to have sentencepiece or tiktoken installed to convert a slow tokenizer
to a fast one.
"""


def _model_dir_declaring_custom_code(tmp_path: Path) -> Path:
    model = tmp_path / "model"
    model.mkdir()
    (model / "tokenizer_config.json").write_text(
        json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}})
    )
    (model / "processor_config.json").write_text(
        json.dumps({"auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}})
    )
    (model / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    return model


def test_declared_custom_code_reads_auto_maps(tmp_path: Path, monkeypatch):
    import app.main as main_module

    model = _model_dir_declaring_custom_code(tmp_path)
    assert main_module.declared_custom_code(str(model)) == [
        "tokenization_qwen4.Qwen4Tokenizer",
        "processing_qwen4.Qwen4VLProcessor",
    ]

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (plain / "tokenizer_config.json").write_text("not json")
    assert main_module.declared_custom_code(str(plain)) == []
    # Neither a directory nor a repository ID.
    assert main_module.declared_custom_code("") == []
    assert main_module.declared_custom_code(str(tmp_path / "missing dir")) == []

    # A repository ID is answered from the Hugging Face cache only. The older
    # tokenizer_config layout lists the pair directly, and a file the
    # repository is known not to have comes back as a non-path sentinel.
    legacy = tmp_path / "legacy_tokenizer_config.json"
    legacy.write_text(json.dumps({"auto_map": ["tokenization_x.XTokenizer", None]}))
    asked = []

    def fake_cache(repo_id, filename):
        asked.append((repo_id, filename))
        return {"tokenizer_config.json": str(legacy), "processor_config.json": object()}.get(filename)

    monkeypatch.setattr(main_module, "try_to_load_from_cache", fake_cache)
    assert main_module.declared_custom_code("org/model") == ["tokenization_x.XTokenizer"]
    assert asked == [
        ("org/model", name) for name in main_module.CUSTOM_CODE_CONFIG_FILES
    ]


def test_failure_hint_explains_silently_skipped_custom_code(tmp_path: Path):
    from app.main import failure_hint

    model = str(_model_dir_declaring_custom_code(tmp_path))
    hint = failure_hint(SILENT_FALLBACK_LOG, {"model": model, "trust_remote_code": False})
    assert hint and "信任模型 repo 的自訂程式碼" in hint
    # Naming what the repository declares tells the user what they would run.
    assert "tokenization_qwen4.Qwen4Tokenizer" in hint
    # Consent was given, so the load failed for some other reason.
    assert failure_hint(SILENT_FALLBACK_LOG, {"model": model, "trust_remote_code": True}) is None
    # A repository without custom code that fails to load is not this problem.
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer"}))
    assert failure_hint(SILENT_FALLBACK_LOG, {"model": str(plain)}) is None
    # Nor is a failure after the model has loaded.
    later = "torch.OutOfMemoryError: CUDA out of memory."
    assert failure_hint(later, {"model": model, "trust_remote_code": False}) is None


def test_read_log_tail_reads_only_the_end(tmp_path: Path):
    from app.main import read_log_tail

    log = tmp_path / "run.log"
    log.write_bytes(b"a" * 100 + "結尾".encode("utf-8"))
    assert read_log_tail(log, limit=6) == "結尾"
    # A cut through a multi-byte character must not raise.
    assert read_log_tail(log, limit=5).endswith("尾")
    assert read_log_tail(tmp_path / "missing.log") == ""


def test_decode_prefix_escapes_keeps_unknown_sequences():
    assert decode_prefix_escapes(r"\n\t\r") == "\n\t\r"
    assert decode_prefix_escapes(r"\\n") == r"\n"
    assert decode_prefix_escapes("no escapes") == "no escapes"
    assert decode_prefix_escapes("dangling\\") == "dangling\\"


@pytest.mark.parametrize(
    "form_id,channel_only",
    [
        ("jobForm", {"ara_lora_rank", "use_ara", "use_ara_lora", "use_piqa"}),
        (
            "araJobForm",
            {
                "offload_outputs_to_cpu", "low_vram_moe", "thinking_direction",
                "direction_scope", "seed_source",
                "max_weight_limit", "whiten_direction", "whitening_shrinkage",
                "refusal_limit", "kl_limit",
                # Heretic 2.x's modifier choice; the ara branch has its own ARA.
                "modifier", "ara_modifier_preserve_row_magnitudes", "ara_modifier_lora_rank",
                "ara_modifier_n_optimization_steps", "ara_modifier_learning_rate",
                "ara_modifier_max_iter", "ara_modifier_history_size",
                "ara_modifier_tolerance_grad", "ara_modifier_tolerance_change",
            },
        ),
    ],
)
def test_job_forms_only_name_real_request_fields(form_id: str, channel_only: set[str]):
    """The "load settings" button matches form controls to request fields by name."""
    html = (
        Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"
    ).read_text(encoding="utf-8")
    start = html.index(f'<form id="{form_id}"')
    block = html[start : html.index("</form>", start)]
    names = set(re.findall(r'name="([a-z_]+)"', block))

    assert not names - set(JobRequest.model_fields)
    # hf_token is write-only, and these are filled in per job, not carried over.
    never_loaded = {
        "hf_token", "heretic_channel", "output_name",
        "reexport_source", "reexport_front_index", "reexport_trial_number",
        # Read from the seed source when the job is created.
        "seed_trials",
    }
    assert set(JobRequest.model_fields) - never_loaded - channel_only == names - never_loaded


def test_direction_scope_is_searched_unless_the_job_fixes_it():
    parsed = tomllib.loads(render_config(JobRequest(model="org/m"), Path("/tmp/o"), "abc123"))
    # Heretic's own behaviour: the config reads as it did before the setting.
    assert "direction_scope" not in parsed["modifier"]["Abliteration"]
    assert "seed_trials" not in parsed
    for chosen, written in (("per_layer", "per layer"), ("global", "global")):
        request = JobRequest(model="org/m", direction_scope=chosen)
        parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
        # The modifier's own name for it, in the modifier's table.
        assert parsed["modifier"]["Abliteration"]["direction_scope"] == written
        assert "direction_scope" not in parsed
    with pytest.raises(ValidationError):
        JobRequest(model="org/m", direction_scope="per layer")
    # The ara branch searches no direction scope.
    with pytest.raises(ValidationError, match="master"):
        JobRequest(model="org/m", heretic_channel="ara", direction_scope="global")


def test_weight_limit_and_whitening_reach_the_modifier_only_when_the_job_changes_them():
    parsed = tomllib.loads(render_config(JobRequest(model="org/m"), Path("/tmp/o"), "abc123"))
    # Heretic's own behaviour: the config of a job from before these settings
    # renders as it did, so retrying it resumes the study it started.
    for setting in ("max_weight_limit", "whiten_direction", "whitening_shrinkage"):
        assert setting not in parsed["modifier"]["Abliteration"]

    request = JobRequest(model="org/m", max_weight_limit=2)
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
    # A float in the modifier's table, where Heretic reads it.
    assert parsed["modifier"]["Abliteration"]["max_weight_limit"] == 2.0
    assert isinstance(parsed["modifier"]["Abliteration"]["max_weight_limit"], float)
    assert "max_weight_limit" not in parsed
    # The shrinkage means nothing without whitening, so it is not written either.
    assert "whitening_shrinkage" not in parsed["modifier"]["Abliteration"]

    request = JobRequest(model="org/m", whiten_direction=True, whitening_shrinkage=0.25)
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
    assert parsed["modifier"]["Abliteration"]["whiten_direction"] is True
    assert parsed["modifier"]["Abliteration"]["whitening_shrinkage"] == 0.25
    assert "max_weight_limit" not in parsed["modifier"]["Abliteration"]
    # Whitening goes with every way of choosing and ablating directions.
    JobRequest(
        model="org/m", whiten_direction=True, thinking_direction=True, direction_scope="per_layer",
        low_vram_moe=True, export_strategy="adapter",
    )

    # Below 1 the attention output could not be sampled from its own range.
    with pytest.raises(ValidationError):
        JobRequest(model="org/m", max_weight_limit=0.5)
    with pytest.raises(ValidationError):
        JobRequest(model="org/m", whiten_direction=True, whitening_shrinkage=0)
    # The ara branch fits its own edit and has neither setting.
    with pytest.raises(ValidationError, match="master"):
        JobRequest(model="org/m", heretic_channel="ara", max_weight_limit=2)
    with pytest.raises(ValidationError, match="master"):
        JobRequest(model="org/m", heretic_channel="ara", whiten_direction=True)


def test_refusal_limit_names_the_scorers_only_when_the_job_sets_one():
    plain = render_config(JobRequest(model="org/m"), Path("/tmp/o"), "abc123")
    # Without a limit the scorers are left to Heretic, as before the setting:
    # the config of an older job renders as it did, and so does a blank field.
    assert "scorers" not in tomllib.loads(plain)
    for blank in (None, "", "  "):
        request = JobRequest(model="org/m", refusal_limit=blank)
        assert request.refusal_limit is None
        assert render_config(request, Path("/tmp/o"), "abc123") == plain

    request = JobRequest(model="org/m", refusal_limit=40)
    rendered = render_config(request, Path("/tmp/o"), "abc123")
    parsed = tomllib.loads(rendered)
    # Heretic's own two scorers in its own order (the trial list is sorted by
    # the objectives in this order), the limit on the refusal one and in its
    # unit: the share of the prompts, not their percentage.
    assert parsed["scorers"] == [
        {
            "plugin": "heretic.scorers.keyword_rate.KeywordRate",
            "optimization": "minimize",
            "constraint_upper": 0.4,
        },
        {"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"},
    ]
    # One more top-level line, ahead of the first table, and nothing else.
    lines = rendered.splitlines()
    (scorers_line,) = [line for line in lines if line.startswith("scorers = ")]
    assert lines.index(scorers_line) < min(i for i, line in enumerate(lines) if line.startswith("["))
    assert [line for line in lines if line != scorers_line] == plain.splitlines()
    # Stored with the job, so a retry renders the same config.
    assert render_config(JobRequest.model_validate(request.model_dump()), Path("/tmp/o"), "abc123") == rendered

    # A trial at the limit is within it: so many refusals out of so many
    # prompts has to be the very number the percentage turns into.
    for percent, refusals, prompts in ((40, 40, 100), (7, 7, 100), (14, 7, 50), (12.5, 1, 8)):
        request = JobRequest(model="org/m", refusal_limit=percent)
        limit = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))["scorers"][0]["constraint_upper"]
        assert float(refusals / prompts) - limit == 0

    # No refusals at all is a limit too, and not the same as none.
    parsed = tomllib.loads(render_config(JobRequest(model="org/m", refusal_limit=0), Path("/tmp/o"), "abc123"))
    limit = parsed["scorers"][0]["constraint_upper"]
    assert limit == 0 and isinstance(limit, float)

    # Every trial is within 100 percent, so that would be no limit at all.
    for invalid in (-1, 100, 150, "forty"):
        with pytest.raises(ValidationError):
            JobRequest(model="org/m", refusal_limit=invalid)
    # The ara branch has its own scoring and no such setting.
    with pytest.raises(ValidationError, match="master"):
        JobRequest(model="org/m", heretic_channel="ara", refusal_limit=40)


def test_refusal_limit_goes_with_the_evaluation_and_search_settings_of_a_job():
    request = JobRequest(
        model="org/m", refusal_limit=25, bad_eval_dataset="JailbreakBench/JBB-Behaviors",
        bad_eval_config="behaviors", bad_eval_split="harmful", bad_eval_column="Goal",
        direction_scope="per_layer", whiten_direction=True,
        seed_trials=[{"attn.o_proj.max_weight": 1.25}],
    )
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
    assert parsed["scorers"][0]["constraint_upper"] == 0.25
    # The scorer that carries the limit is the one these sections configure.
    assert "prompts" in parsed["scorer"]["KeywordRate"]
    assert parsed["modifier"]["Abliteration"]["direction_scope"] == "per layer"
    assert parsed["seed_trials"] == [{"attn.o_proj.max_weight": 1.25}]


def test_kl_limit_goes_on_the_kl_scorer_and_a_job_without_one_renders_as_before():
    plain = render_config(JobRequest(model="org/m"), Path("/tmp/o"), "abc123")
    for blank in (None, "", "  "):
        request = JobRequest(model="org/m", kl_limit=blank)
        assert request.kl_limit is None
        assert render_config(request, Path("/tmp/o"), "abc123") == plain

    def scorers_line(**limits) -> str:
        lines = render_config(JobRequest(model="org/m", **limits), Path("/tmp/o"), "abc123").splitlines()
        (line,) = [text for text in lines if text.startswith("scorers = ")]
        # One more top-level line, ahead of the first table, and nothing else.
        assert lines.index(line) < min(i for i, text in enumerate(lines) if text.startswith("["))
        assert [text for text in lines if text != line] == plain.splitlines()
        return line

    keyword = 'plugin = "heretic.scorers.keyword_rate.KeywordRate", optimization = "minimize"'
    divergence = 'plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize"'
    # With the refusal limit alone, the very line a job got before there was a
    # second limit: retrying such a job continues its study with the config it
    # was started with.
    assert scorers_line(refusal_limit=40) == (
        f"scorers = [{{ {keyword}, constraint_upper = 0.4 }}, {{ {divergence} }}]"
    )
    # Each limit on its own scorer, in that scorer's unit: KL as it is.
    assert scorers_line(kl_limit=0.12) == (
        f"scorers = [{{ {keyword} }}, {{ {divergence}, constraint_upper = 0.12 }}]"
    )
    assert scorers_line(refusal_limit=40, kl_limit=0.12) == (
        f"scorers = [{{ {keyword}, constraint_upper = 0.4 }}, {{ {divergence}, constraint_upper = 0.12 }}]"
    )

    request = JobRequest(model="org/m", refusal_limit=40, kl_limit=0.12)
    rendered = render_config(request, Path("/tmp/o"), "abc123")
    # Heretic's own two scorers in its own order, as with one limit.
    assert tomllib.loads(rendered)["scorers"] == [
        {
            "plugin": "heretic.scorers.keyword_rate.KeywordRate",
            "optimization": "minimize",
            "constraint_upper": 0.4,
        },
        {
            "plugin": "heretic.scorers.kl_divergence.KLDivergence",
            "optimization": "minimize",
            "constraint_upper": 0.12,
        },
    ]
    # Stored with the job, so a retry renders the same config.
    assert render_config(JobRequest.model_validate(request.model_dump()), Path("/tmp/o"), "abc123") == rendered

    # A float in the config whatever was typed: a whole number, a very small one.
    for typed, value in ((1, 1.0), ("0.25", 0.25), (0.00001, 1e-05)):
        parsed = tomllib.loads(render_config(JobRequest(model="org/m", kl_limit=typed), Path("/tmp/o"), "abc123"))
        limit = parsed["scorers"][1]["constraint_upper"]
        assert limit == value and isinstance(limit, float)
        assert "constraint_upper" not in parsed["scorers"][0]

    # No changed model has a KL divergence of 0, so that would be a limit no
    # trial meets; and Optuna refuses a constraint that is not a number.
    for invalid in (0, -0.1, "low", float("inf"), float("nan")):
        with pytest.raises(ValidationError):
            JobRequest(model="org/m", kl_limit=invalid)
    # The ara branch has its own scoring and no such setting.
    with pytest.raises(ValidationError, match="master"):
        JobRequest(model="org/m", heretic_channel="ara", kl_limit=0.12)


def test_trial_history_marks_the_trials_above_either_limit():
    request = JobRequest(
        model="org/m", n_trials=6, n_startup_trials=2, refusal_limit=40, kl_limit=0.1155,
    ).model_dump()
    data = trial_history(MASTER_TRIAL_LOG, request)
    assert [(t["refusals"], t["kl"]) for t in data["trials"]] == [
        (94, 0.0084), (40, 0.1155), (20, 0.272), (41, 0.3),
    ]
    assert [t["over_refusal_limit"] for t in data["trials"]] == [True, False, False, True]
    # At the limit is within it, for this one too.
    assert [t["over_kl_limit"] for t in data["trials"]] == [False, False, True, True]
    # What the optimizer goes by: within both, or not acceptable.
    assert [t["over_limit"] for t in data["trials"]] == [True, False, True, True]
    assert data["kl_limit"] == 0.1155
    assert data["refusal_limit"] == {"percent": 40.0, "count": 40.0}

    only = trial_history(MASTER_TRIAL_LOG, JobRequest(model="org/m", kl_limit=0.2).model_dump())
    assert only["refusal_limit"] is None and only["kl_limit"] == 0.2
    assert [t["over_limit"] for t in only["trials"]] == [False, False, True, True]
    assert not any(t["over_refusal_limit"] for t in only["trials"])
    # Known before the first trial, unlike the refusal limit's count.
    assert trial_history("", JobRequest(model="org/m", kl_limit=0.2).model_dump())["kl_limit"] == 0.2

    # A job from before the setting has no value for it.
    older = JobRequest(model="org/m", refusal_limit=40).model_dump()
    del older["kl_limit"]
    data = trial_history(MASTER_TRIAL_LOG, older)
    assert data["kl_limit"] is None
    assert [t["over_limit"] for t in data["trials"]] == [True, False, False, True]
    assert not any(t["over_kl_limit"] for t in data["trials"])


def test_a_reexport_keeps_the_limits_its_source_searched_with(tmp_path: Path, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main_module, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    (tmp_path / "jobs").mkdir()

    class FakeVersionManager:
        def runtime_info(self, slot=None):
            return {"slot": "A", "commit": "deadbeef", "path": str(tmp_path), "patches_signature": "sig"}

        def expected_patches_signature(self):
            return "sig"

    monkeypatch.setattr(
        main_module, "heretic_version_managers",
        {"master": FakeVersionManager(), "ara": FakeVersionManager()},
    )
    monkeypatch.setattr(main_module.JobManager, "_run", lambda self, job_id: None)

    manager = main_module.JobManager()
    source_request = main_module.JobRequest(
        model="org/model", export_strategy="adapter", refusal_limit=40, kl_limit=0.12,
    )
    source = main_module.Job(
        id="a" * 12, status="completed", request=source_request.model_dump(),
        output_directory=str(tmp_path / "outputs" / "model-heretic-aaaaaa"),
        created_at=main_module.utc_now(), heretic_channel="master",
    )
    manager.jobs[source.id] = source

    (created,) = manager.create_reexports(
        source, [{"front_index": 1, "trial": 37, "refusals": 21, "denominator": 100, "kl": 0.085}]
    )
    assert (created.request["refusal_limit"], created.request["kl_limit"]) == (40.0, 0.12)

    def scorers(text: str) -> list[str]:
        return [line for line in text.splitlines() if line.startswith("scorers = ")]

    config = (tmp_path / "jobs" / created.id / "config.toml").read_text(encoding="utf-8")
    # The scorers the study was run with, limits and all: a config that named
    # other ones would not describe the study it continues.
    assert len(scorers(config)) == 1
    assert scorers(config) == scorers(render_config(source_request, tmp_path / "o", source.id))
    assert tomllib.loads(config)["trial_index"] == 1


def test_trial_front_is_read_the_same_from_a_log_with_trials_above_the_limit():
    # Heretic says so when a trial is above its limit. The front the WebUI
    # offers for export is read from the scores alone, like Heretic's own list.
    log = """
Running trial 1 of 3...
  * Keywords: 60/100
  * KL divergence: 0.0300
  * Keywords is above its limit: infeasible for the optimizer
Running trial 2 of 3...
  * Keywords: 20/100
  * KL divergence: 0.2000
Running trial 3 of 3...
  * Keywords: 45/100
  * KL divergence: 0.0500
  * Keywords is above its limit: infeasible for the optimizer
"""
    data = parse_trial_log(log)
    assert data["completed"] == 3
    assert [(trial["trial"], trial["refusals"], trial["kl"]) for trial in data["front"]] == [
        (2, 20, 0.2), (3, 45, 0.05), (1, 60, 0.03),
    ]
    assert data == parse_trial_log("\n".join(line for line in log.splitlines() if "limit" not in line))

    # The same for the KL limit, whose line starts like the score's own.
    log = """
Running trial 1 of 2...
  * Refusals: 20/100
  * KL divergence: 0.2000
  * KL divergence is above its limit: infeasible for the optimizer
Running trial 2 of 2...
  * Refusals: 60/100
  * KL divergence: 0.3000
  * Refusals is above its limit: infeasible for the optimizer
  * KL divergence is above its limit: infeasible for the optimizer
"""
    data = parse_trial_log(log)
    assert data["completed"] == 2
    assert [(trial["trial"], trial["refusals"], trial["kl"]) for trial in data["front"]] == [(1, 20, 0.2)]
    assert data == parse_trial_log("\n".join(line for line in log.splitlines() if "limit" not in line))


# A master job's log as Heretic 2.x writes it: the unmodified model's scores,
# then every trial with its refusals before its KL divergence.
MASTER_TRIAL_LOG = """
Getting baseline scores...
* Baseline Refusals: 97/100
* Baseline KL divergence: 0 (by definition)

Running trial 1 of 6...
  * Refusals: 94/100
  * KL divergence: 0.0084
Running trial 2 of 6...
  * Refusals: 40/100
  * KL divergence: 0.1155
Running trial 3 of 6...
  * Refusals: 20/100
  * KL divergence: 0.2720
Running trial 4 of 6...
  * Refusals: 41/100
  * KL divergence: 0.3000
  * Refusals is above its limit: infeasible for the optimizer
Running trial 5 of 6...
  * Refusals: 83/100
"""


def test_trial_history_gives_every_trial_with_what_a_chart_reads_it_against():
    request = JobRequest(
        model="org/m", n_trials=6, n_startup_trials=2, refusal_limit=40,
        direction_scope="per_layer", seed_trials=[{"attn.o_proj.max_weight": 1.25}],
    ).model_dump()
    data = trial_history(MASTER_TRIAL_LOG, request)

    # The job is still running: trial 5 has one score, so it is not a trial yet.
    assert (data["completed"], data["total"]) == (4, 6)
    assert [(t["trial"], t["refusals"], t["denominator"], t["kl"]) for t in data["trials"]] == [
        (1, 94, 100, 0.0084), (2, 40, 100, 0.1155), (3, 20, 100, 0.272), (4, 41, 100, 0.3),
    ]
    # Their place on the front the export list shows, and None off it.
    assert [t["front_index"] for t in data["trials"]] == [2, 1, 0, None]
    front = parse_trial_log(MASTER_TRIAL_LOG)["front"]
    assert [t["trial"] for t in front] == [3, 2, 1]
    # 40 of 100 is at a limit of 40 percent, not above it: Heretic compares the same way.
    assert [t["over_limit"] for t in data["trials"]] == [True, False, False, True]
    assert data["refusal_limit"] == {"percent": 40.0, "count": 40.0}
    assert data["kl_limit"] is None
    assert data["startup_trials"] == 2
    assert data["seed_trials"] == 1
    assert data["baseline"] == {"refusals": 97, "denominator": 100}


def test_trial_history_of_a_job_without_a_limit_and_of_an_ara_log():
    plain = trial_history(MASTER_TRIAL_LOG, JobRequest(model="org/m").model_dump())
    assert plain["refusal_limit"] is None and plain["kl_limit"] is None
    assert not any(
        trial["over_limit"] or trial["over_refusal_limit"] or trial["over_kl_limit"] for trial in plain["trials"]
    )
    assert plain["startup_trials"] == 60 and plain["seed_trials"] == 0

    # ara prints the KL divergence first and names the baseline differently.
    ara_log = """
* Initial refusals: 15/16

Running trial 1 of 3...
  * KL divergence: 0.0000
  * Refusals: 15/16
Running trial 2 of 3...
  * KL divergence: 2.9000
  * Refusals: 2/16
"""
    ara = trial_history(ara_log, JobRequest(model="org/m", heretic_channel="ara", n_trials=3, n_startup_trials=2).model_dump())
    assert [(t["trial"], t["refusals"], t["denominator"], t["kl"], t["front_index"]) for t in ara["trials"]] == [
        (1, 15, 16, 0.0, 1), (2, 2, 16, 2.9, 0),
    ]
    assert ara["baseline"] == {"refusals": 15, "denominator": 16}
    assert ara["refusal_limit"] is None and ara["total"] == 3


def test_trial_history_before_the_first_trial_has_finished():
    log = MASTER_TRIAL_LOG.split("Running trial 1")[0] + "Running trial 1 of 6...\n"
    data = trial_history(log, JobRequest(model="org/m", refusal_limit=40).model_dump())
    assert data["trials"] == [] and data["completed"] == 0 and data["total"] == 6
    # The limit in prompts is known from the baseline, which is scored on the same ones.
    assert data["refusal_limit"] == {"percent": 40.0, "count": 40.0}
    assert trial_history("", JobRequest(model="org/m", refusal_limit=40).model_dump())["refusal_limit"] == {
        "percent": 40.0, "count": None,
    }
    # A limit that falls between two counts keeps its fraction: 40 percent of 16 prompts.
    small = trial_history("* Baseline Refusals: 15/16\n", JobRequest(model="org/m", refusal_limit=40).model_dump())
    assert small["refusal_limit"]["count"] == pytest.approx(6.4)


def test_a_retried_job_does_not_turn_the_baseline_into_a_trial():
    # The job stopped in trial 2. The retry appends to the log, and Heretic
    # prints the unmodified model's scores again before it runs trial 2 anew.
    log = """
* Baseline Refusals: 97/100
* Baseline KL divergence: 0 (by definition)
Running trial 1 of 3...
  * Refusals: 60/100
  * KL divergence: 0.0500
Running trial 2 of 3...

--- 2026-12-09T00:00:00+00:00：重試任務（沿用現有 checkpoint）---
* Baseline Refusals: 97/100
* Baseline KL divergence: 0 (by definition)
Running trial 2 of 3...
  * Refusals: 40/100
  * KL divergence: 0.1000
"""
    data = parse_trial_log(log)
    assert data["completed"] == 2
    assert [(t["trial"], t["refusals"], t["kl"]) for t in data["front"]] == [(2, 40, 0.1), (1, 60, 0.05)]
    history = trial_history(log, JobRequest(model="org/m").model_dump())
    assert [(t["trial"], t["refusals"], t["kl"]) for t in history["trials"]] == [(1, 60, 0.05), (2, 40, 0.1)]
    assert history["baseline"] == {"refusals": 97, "denominator": 100}


def test_trial_history_endpoint_serves_running_and_finished_jobs(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    request = JobRequest(model="org/m", n_trials=6, n_startup_trials=2, refusal_limit=40)
    for job_id, status in (("c" * 12, "running"), ("d" * 12, "completed")):
        job = Job(
            id=job_id, status=status, request=request.model_dump(),
            output_directory=str(tmp_path / "out"), created_at=main_module.utc_now(),
        )
        monkeypatch.setitem(main_module.manager.jobs, job_id, job)
    monkeypatch.setattr(main_module.JobManager, "log_text", lambda self, job_id: MASTER_TRIAL_LOG)
    client = TestClient(main_module.app)

    for job_id in ("c" * 12, "d" * 12):
        response = client.get(f"/api/jobs/{job_id}/trial-history")
        assert response.status_code == 200
        data = response.json()
        assert set(data) == {
            "completed", "total", "trials", "startup_trials", "seed_trials", "refusal_limit", "kl_limit",
            "baseline",
        }
        assert data["completed"] == 4 and len(data["trials"]) == 4
        assert set(data["trials"][0]) == {
            "trial", "refusals", "denominator", "kl", "front_index",
            "over_limit", "over_refusal_limit", "over_kl_limit",
        }
        assert data["refusal_limit"] == {"percent": 40.0, "count": 40.0}
    assert client.get(f"/api/jobs/{'e' * 12}/trial-history").status_code == 404

    # What the export list is built from is what it was: the front and nothing else.
    data = client.get(f"/api/jobs/{'d' * 12}/trials").json()
    assert set(data) == {"completed", "total", "front", "exportable", "needs_snapshot"}
    assert [set(entry) for entry in data["front"]] == [
        {"trial", "refusals", "denominator", "kl", "front_index", "has_snapshot"}
    ] * 3
    assert [entry["trial"] for entry in data["front"]] == [3, 2, 1]
    assert data["completed"] == 4 and data["total"] == 6


def test_the_trial_chart_script_is_loaded_before_the_script_that_starts_it():
    static = Path(__file__).resolve().parent.parent / "app" / "static"
    page = (static / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r'<script src="/static/([\w.-]+)\?v=([\w-]+)"', page)
    assert [name for name, _ in scripts] == ["i18n.js", "trial-chart.js", "ollama-models.js", "hf-upload.js", "app.js"]
    # One version for all of them, or a browser keeps an old half of the pair.
    assert len({version for _, version in scripts}) == 1
    application = (static / "app.js").read_text(encoding="utf-8")
    chart = (static / "trial-chart.js").read_text(encoding="utf-8")
    assert "function initTrialChart()" in chart and "initTrialChart();" in application
    assert "await refreshTrialChart();" in application
    # Every plot the script draws into exists on the page.
    for plot in re.findall(r"'#(trial\w+Plot)'", chart):
        assert f'id="{plot}"' in page


def _i18n_catalogs() -> dict[str, list[str]]:
    """The keys of every language in i18n.js, in order, duplicates included."""
    text = (Path(__file__).resolve().parent.parent / "app" / "static" / "i18n.js").read_text(encoding="utf-8")
    parts = re.split(r"\n  (?:'([\w-]+)'|(\w+)): \{\n", text)
    catalogs = {}
    for index in range(1, len(parts), 3):
        language = parts[index] or parts[index + 1]
        # Values are single- or double-quoted and may contain colons.
        body = re.sub(r"'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\"", "''", parts[index + 2])
        catalogs[language] = re.findall(r"(?:^|[\s,{])([A-Za-z_]\w*)\s*:", body)
    return catalogs


def test_every_language_has_the_same_ui_texts():
    catalogs = _i18n_catalogs()
    assert list(catalogs) == ["zh-TW", "zh-CN", "en", "ja"]
    reference = set(catalogs["zh-TW"])
    assert len(reference) > 300
    for language, keys in catalogs.items():
        # A key given twice keeps only its second text.
        assert len(keys) == len(set(keys)), language
        assert set(keys) == reference, (language, sorted(set(keys) ^ reference))


def test_every_static_asset_carries_the_same_version():
    page = (Path(__file__).resolve().parent.parent / "app" / "static" / "index.html").read_text(encoding="utf-8")
    versions = re.findall(r'/static/[\w.-]+\?v=([\w-]+)"', page)
    # The stylesheet and the five scripts: a browser keeps none of them from before.
    assert len(versions) == 6
    assert len(set(versions)) == 1


def test_seed_trials_are_written_as_the_study_parameters_they_are():
    seeds = [
        {
            "direction_scope": "per layer", "direction_index": 32.050485051487556,
            "attn.o_proj.max_weight": 1.4660252994526086, "mlp.down_proj.max_weight": -0.1,
        },
        {"mlp.experts.down_proj.min_weight_distance": 18},
    ]
    request = JobRequest(model="org/m", seed_source="a" * 12, seed_trials=seeds)
    text = render_config(request, Path("/tmp/o"), "abc123")
    parsed = tomllib.loads(text)
    # A top-level setting of Heretic, each set with its dotted names intact
    # and every float exactly as the source study recorded it.
    assert parsed["seed_trials"] == [
        seeds[0], {"mlp.experts.down_proj.min_weight_distance": 18.0},
    ]
    assert "seed_trials" not in parsed["modifier"]["Abliteration"]
    # Where they came from is the WebUI's business, not Heretic's.
    assert "seed_source" not in text
    # The scorer tables before them are left as they were.
    assert parsed["scorer"]["KeywordRate"]["prompts"]["dataset"] == "mlabonne/harmful_behaviors"

    def rejected(sets, match="起始 trial"):
        with pytest.raises(ValidationError, match=match):
            JobRequest(model="org/m", seed_trials=sets)

    # Names and choices end up in the config as strings.
    rejected([{'x"\ny = 1': 1.0}])
    rejected([{"direction_scope": 'per layer"\n'}])
    rejected([{"x": float("nan")}])
    rejected([{}])
    with pytest.raises(ValidationError):
        JobRequest(model="org/m", seed_trials=[{"x": 1.0}] * 9)
    with pytest.raises(ValidationError, match="master"):
        JobRequest(model="org/m", heretic_channel="ara", seed_trials=[{"x": 1.0}])
    with pytest.raises(ValidationError, match="master"):
        JobRequest(model="org/m", heretic_channel="ara", seed_source="a" * 12)


def _study_journal(path: Path, trials: list[tuple], directions=(1, 1)) -> None:
    """A journal as Optuna writes it: one trial per (state, values, scope index, weight)."""
    scope = json.dumps(
        {"name": "CategoricalDistribution", "attributes": {"choices": ["global", "per layer"]}}
    )
    number = json.dumps(
        {"name": "FloatDistribution", "attributes": {"step": None, "low": 0.8, "high": 1.5, "log": False}}
    )
    operations: list[dict] = [
        {"op_code": 0, "worker_id": "w", "study_name": "heretic", "directions": list(directions)},
        {"op_code": 2, "worker_id": "w", "study_id": 0, "user_attr": {"finished": False}},
    ]
    for trial_id, (state, values, scope_index, weight) in enumerate(trials):
        operations += [
            {"op_code": 4, "worker_id": "w", "study_id": 0, "datetime_start": "2026-12-06T02:54:41+00:00"},
            {
                "op_code": 5, "worker_id": "w", "trial_id": trial_id, "param_name": "direction_scope",
                "param_value_internal": scope_index, "distribution": scope,
            },
            {
                "op_code": 5, "worker_id": "w", "trial_id": trial_id,
                "param_name": "attn.o_proj.max_weight",
                "param_value_internal": weight, "distribution": number,
            },
            {"op_code": 8, "worker_id": "w", "trial_id": trial_id, "user_attr": {"index": trial_id + 1}},
        ]
        if state is not None:
            operations.append(
                {"op_code": 6, "worker_id": "w", "trial_id": trial_id, "state": state, "values": values}
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    # The last line of a running study's journal may still be half written.
    path.write_text(
        "".join(json.dumps(operation) + "\n" for operation in operations) + '{"op_code": 6, "tri',
        encoding="utf-8",
    )


def test_study_journal_gives_the_best_trials_of_a_study(tmp_path: Path):
    journal = tmp_path / "study.jsonl"
    _study_journal(
        journal,
        [
            (1, [0.48, 0.17], 1, 1.0),    # beaten on both scores by the next one
            (1, [0.27, 0.07], 0, 1.47),
            (1, [0.60, 0.03], 1, 0.9),
            (1, [0.27, 0.07], 1, 1.2),    # the same scores again
            (3, None, 0, 1.5),            # failed
            (None, None, 0, 1.1),         # still running
            (1, [0.14, 0.12], 0, 1.3),
        ],
    )
    directions, trials = study_journal.read_trials(journal)
    assert directions == [1, 1] and len(trials) == 7
    assert trials[4]["state"] == 3 and trials[5]["state"] is None
    assert trials[1]["params"] == {"direction_scope": "global", "attn.o_proj.max_weight": 1.47}

    front = study_journal.pareto_front(directions, trials)
    # Fewest refusals first.
    assert [trial["number"] for trial in front] == [6, 1, 2]
    assert study_journal.seed_trials(journal, 2) == [
        {"direction_scope": "global", "attn.o_proj.max_weight": 1.3},
        {"direction_scope": "global", "attn.o_proj.max_weight": 1.47},
    ]
    assert len(study_journal.seed_trials(journal, 8)) == 3

    # An objective that is maximized is better when it is larger.
    _study_journal(journal, [(1, [0.9, 0.1], 0, 1.0), (1, [0.5, 0.1], 0, 1.1)], directions=(2, 1))
    directions, trials = study_journal.read_trials(journal)
    assert [trial["number"] for trial in study_journal.pareto_front(directions, trials)] == [0]

    # Nothing finished, nothing to start from.
    _study_journal(journal, [(None, None, 0, 1.0), (3, None, 0, 1.0)])
    assert study_journal.seed_trials(journal, 8) == []


def test_create_job_takes_its_seed_trials_from_the_source_study(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    created = []

    def fake_create(self, request):
        created.append(request)
        return main_module.Job(
            id="f" * 12, status="queued", request=request.model_dump(),
            output_directory=str(tmp_path / "out"), created_at=main_module.utc_now(),
        )

    monkeypatch.setattr(main_module.JobManager, "create", fake_create)
    client = TestClient(main_module.app)

    def source_job(job_id: str, trials: list | None, **request) -> None:
        source_request = main_module.JobRequest(**{"model": "org/m", **request})
        job = main_module.Job(
            id=job_id, status="completed", request=source_request.model_dump(),
            output_directory=str(tmp_path / "out" / job_id),
            created_at=main_module.utc_now(), heretic_channel=source_request.heretic_channel,
        )
        monkeypatch.setitem(main_module.manager.jobs, job_id, job)
        (tmp_path / "jobs" / job_id).mkdir(parents=True)
        (tmp_path / "jobs" / job_id / "config.toml").write_text(
            render_config(source_request, tmp_path / "out", job_id), encoding="utf-8"
        )
        if trials is not None:
            _study_journal(tmp_path / "checkpoints" / job_id / "org--m.jsonl", trials)

    def post(source: str, **extra):
        return client.post("/api/jobs", json={"model": "org/m", "seed_source": source, **extra})

    finished = [(1, [0.27 + n / 100, 0.07 - n / 1000], 0, 1.4 - n / 100) for n in range(12)]
    source_job("a" * 12, finished)
    response = post("a" * 12, direction_scope="per_layer")
    assert response.status_code == 202
    (request,) = created
    # The best of the study, no more than a new study should spend on them,
    # and stored with the job so a retry renders the same config.
    assert len(request.seed_trials) == main_module.SEED_TRIAL_LIMIT == 8
    assert request.seed_trials[0] == {"direction_scope": "global", "attn.o_proj.max_weight": 1.4}
    assert response.json()["request"]["seed_trials"] == request.seed_trials
    assert request.direction_scope == "per_layer"

    # Without a source nothing is read, and sets sent along are used as they are.
    created.clear()
    assert client.post("/api/jobs", json={"model": "org/m", "seed_trials": [{"x": 1.0}]}).status_code == 202
    assert created[0].seed_trials == [{"x": 1.0}]

    created.clear()
    assert post("9" * 12).status_code == 404
    # Positions and distances count layers of the model that was searched.
    source_job("b" * 12, finished, model="org/other")
    response = post("b" * 12)
    assert response.status_code == 409 and "org/other" in response.json()["detail"]
    # The ara branch searches other parameters.
    source_job("c" * 12, finished, heretic_channel="ara")
    assert post("c" * 12).status_code == 409
    source_job("d" * 12, None)
    assert "checkpoint" in post("d" * 12).json()["detail"]
    source_job("e" * 12, [(None, None, 0, 1.0)])
    response = post("e" * 12)
    assert response.status_code == 409 and "trial" in response.json()["detail"]
    assert not created

    # A re-export has no study of its own: it reads the one it continued.
    source_job("1" * 12, None, reexport_source="a" * 12, reexport_front_index=0, reexport_trial_number=2)
    assert post("1" * 12).status_code == 202
    assert created[0].seed_trials == request.seed_trials


@pytest.fixture
def job_post(tmp_path: Path, monkeypatch):
    """POST /api/jobs with JobManager.create replaced; returns (post, created requests)."""
    from fastapi.testclient import TestClient

    import app.main as main_module

    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    created = []

    def fake_create(self, request):
        created.append(request)
        return main_module.Job(
            id="f" * 12, status="queued", request=request.model_dump(),
            output_directory=str(tmp_path / "out"), created_at=main_module.utc_now(),
        )

    monkeypatch.setattr(main_module.JobManager, "create", fake_create)
    client = TestClient(main_module.app)
    return (lambda body: client.post("/api/jobs", json={"model": "org/m", **body})), created


HAND_ABLITERATION_SET = {
    "direction_scope": "per layer", "direction_index": 12.5,
    "attn.o_proj.max_weight": 1.2, "mlp.down_proj.min_weight_distance": 4.0,
}


def test_create_job_refuses_typed_sets_together_with_a_seed_source(job_post):
    post, created = job_post
    response = post({"seed_source": "a" * 12, "seed_trials": [HAND_ABLITERATION_SET]})
    # Refused before the source is even looked up (it does not exist here).
    assert response.status_code == 422
    assert "起點任務與手動輸入的起始 trial 參數不能同時使用" in response.text
    response = post({"modifier": "ara", "seed_source": "a" * 12, "seed_trials": [ARA_SEED]})
    assert response.status_code == 422
    assert not created
    # An empty list next to a source is no typed set: the source is looked up.
    assert post({"seed_source": "a" * 12, "seed_trials": []}).status_code == 404


def test_create_job_takes_typed_sets_of_either_modifier(job_post):
    post, created = job_post
    assert post({"seed_trials": [HAND_ABLITERATION_SET]}).status_code == 202
    assert post({"modifier": "ara", "seed_trials": [ARA_SEED, {**ARA_SEED, "neighbor_count": 4.0}]}).status_code == 202
    assert created[0].seed_trials == [HAND_ABLITERATION_SET] and created[0].seed_source is None
    assert created[1].seed_trials[1]["neighbor_count"] == 4.0
    # Each modifier's sets only with that modifier.
    assert post({"modifier": "ara", "seed_trials": [HAND_ABLITERATION_SET]}).status_code == 422
    assert post({"seed_trials": [ARA_SEED]}).status_code == 422


def test_typed_seed_sets_are_capped_like_a_sources(job_post):
    post, created = job_post
    sets = [{**HAND_ABLITERATION_SET, "direction_index": float(index)} for index in range(9)]
    assert post({"seed_trials": sets[:app_main.SEED_TRIAL_LIMIT]}).status_code == 202
    response = post({"seed_trials": sets})
    assert response.status_code == 422
    assert f"起始 trial 參數最多 {app_main.SEED_TRIAL_LIMIT} 組" in response.text
    assert len(created) == 1
    with pytest.raises(ValidationError, match="最多"):
        JobRequest(model="org/m", seed_trials=sets)


def test_a_seeded_jobs_stored_request_still_makes_re_exports(tmp_path: Path, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main_module, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    (tmp_path / "jobs").mkdir()

    class FakeVersionManager:
        def runtime_info(self, slot=None):
            return {"slot": "A", "commit": "deadbeef", "path": str(tmp_path), "patches_signature": "sig"}

        def expected_patches_signature(self):
            return "sig"

    monkeypatch.setattr(main_module, "heretic_version_managers", {"master": FakeVersionManager()})
    monkeypatch.setattr(main_module.JobManager, "_run", lambda self, job_id: None)
    # As with_seed_trials stores it: the source's id and the sets read from it.
    seeded = JobRequest(model="org/m", seed_source="a" * 12, seed_trials=[HAND_ABLITERATION_SET])
    with pytest.raises(ValidationError):
        main_module.JobCreateRequest.model_validate(seeded.model_dump())
    source = main_module.Job(
        id="b" * 12, status="completed", request=seeded.model_dump(),
        output_directory=str(tmp_path / "outputs" / "m-heretic-bbbbbb"), created_at=main_module.utc_now(),
    )
    manager = main_module.JobManager()
    manager.jobs[source.id] = source
    (created,) = manager.create_reexports(source, [{"front_index": 1, "trial": 7}])
    assert created.request["seed_source"] == "a" * 12
    assert created.request["seed_trials"] == [HAND_ABLITERATION_SET]
    assert created.request["reexport_source"] == source.id


def test_split_range_resolves_only_what_it_can_compare():
    assert split_range("train") == (0, math.inf)
    assert split_range("train[:400]") == (0, 400)
    assert split_range("train[400:500]") == (400, 500)
    assert split_range("train[500:]") == (500, math.inf)
    # Percentages, negative indices, and multi-part specs stay Heretic's problem.
    assert split_range("train[:10%]") is None
    assert split_range("train[-100:]") is None
    assert split_range("train[:400]+train[600:]") is None


def test_job_request_rejects_empty_split_ranges():
    base = dict(model="m", good_dataset="/a.txt", bad_dataset="/b.txt")

    # This is the config that reached Heretic and died as
    # "torch.cat(): expected a non-empty list of Tensors".
    with pytest.raises(ValidationError, match="空區間"):
        JobRequest(**base, good_eval_split="train[500:500]")
    with pytest.raises(ValidationError, match="空區間"):
        JobRequest(**base, bad_eval_split="train[600:500]")
    with pytest.raises(ValidationError, match="空區間"):
        JobRequest(**base, good_split="train[500:500]")
    # Evaluation fields are not emitted at all when evaluation is upstream's.
    JobRequest(**base, eval_follows_direction=False, good_eval_split="train[500:500]")


def test_job_request_rejects_evaluating_on_the_direction_prompts():
    base = dict(model="m", good_dataset="/a.txt", bad_dataset="/b.txt")

    with pytest.raises(ValidationError, match="重疊"):
        JobRequest(**base, good_split="train", bad_split="train")
    with pytest.raises(ValidationError, match="重疊"):
        JobRequest(**base, good_split="train[:600]", bad_split="train[:600]")
    # The defaults are disjoint, and a different split name cannot overlap.
    JobRequest(**base)
    JobRequest(**base, good_split="train", good_eval_split="test[:100]",
               bad_split="train", bad_eval_split="test[:100]")


def test_job_request_rejects_eval_split_from_another_split_of_a_resolved_config():
    # Only the direction splits get materialized, so a "test" evaluation split
    # would point config.toml at a file the resolver never wrote.
    with pytest.raises(ValidationError):
        JobRequest(
            model="org/m", good_dataset="org/ds", good_config="good_1000",
            good_split="train[:400]", good_eval_split="test[:100]",
        )
    # Without a config the dataset is loaded by id, so any split is fine.
    JobRequest(model="org/m", good_split="train[:400]", good_eval_split="test[:100]")


def test_job_request_checks_an_evaluation_dataset_of_its_own():
    config_side = dict(
        model="org/m", bad_dataset="org/ds", bad_config="harmful_1000",
        bad_split="train[:400]", bad_column="prompt",
    )
    # It is resolved by itself, so its split need not be the direction split's,
    JobRequest(**config_side, **JBB)
    JobRequest(**config_side, bad_eval_dataset="org/ds", bad_eval_config="harmful_1000",
               bad_eval_split="test[:100]", bad_eval_column="prompt")
    # but naming the direction dataset again does not get around the overlap,
    with pytest.raises(ValidationError, match="重疊"):
        JobRequest(**config_side, bad_eval_dataset="org/ds", bad_eval_config="harmful_1000",
                   bad_eval_split="train[300:500]", bad_eval_column="prompt")
    with pytest.raises(ValidationError, match="重疊"):
        JobRequest(model="org/m", bad_eval_dataset="mlabonne/harmful_behaviors",
                   bad_eval_split="train[:100]")
    # which another config of that dataset, or another dataset, cannot have.
    JobRequest(**config_side, bad_eval_dataset="org/ds", bad_eval_config="other",
               bad_eval_split="train[:100]")
    JobRequest(model="org/m", bad_eval_dataset="org/other", bad_eval_split="train[:100]")
    # Its split is read even when evaluation otherwise stays upstream's.
    with pytest.raises(ValidationError, match="空區間"):
        JobRequest(model="org/m", eval_follows_direction=False,
                   bad_eval_dataset="org/other", bad_eval_split="train[5:5]")
    # A side without one keeps the rule for datasets that have a config.
    with pytest.raises(ValidationError, match="同名"):
        JobRequest(**config_side, good_eval_dataset="org/benign", bad_eval_split="test[:100]")


def test_resolved_prompt_path_is_deterministic_and_selection_specific():
    a = resolved_prompt_path("org/ds", "cfg_a", "train[:400]", "prompt")
    assert a == resolved_prompt_path("org/ds", "cfg_a", "train", "prompt")  # slice ignored
    assert a != resolved_prompt_path("org/ds", "cfg_b", "train", "prompt")  # config matters
    assert a != resolved_prompt_path("org/ds", "cfg_a", "train", "text")    # column matters
    assert a.name.startswith("org-ds--cfg_a") and a.suffix == ".txt"


def test_prompt_source_switches_on_config():
    assert prompt_source("org/ds", "train", "prompt", None) == ("org/ds", "train", "prompt")
    dataset, split, column = prompt_source("org/ds", "train[:400]", "prompt", "cfg")
    assert dataset.endswith(".txt") and split == "train[:400]" and column == "text"


def test_resolve_dataset_configs_runs_resolver_and_caches(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("app.main.DATASET_RESOLVED_DIR", tmp_path / "resolved")
    calls = []

    class FakeCompleted:
        returncode = 0
        stdout = "已寫入 400 筆 prompt\n"

    def fake_run(command, **kwargs):
        calls.append(command)
        return FakeCompleted()

    monkeypatch.setattr("app.main.subprocess.run", fake_run)
    request = {
        "good_dataset": "wangzhang/abliterix-datasets", "good_split": "train[:400]",
        "good_column": "prompt", "good_config": "good_1000",
        "bad_dataset": "mlabonne/harmful_behaviors", "bad_split": "train[:400]",
        "bad_column": "text", "bad_config": None,
    }
    log = tmp_path / "run.log"
    resolve_dataset_configs(request, {"HF_TOKEN": "x"}, log)
    # Only the config-bearing (good) side ran; bad side passed through untouched.
    assert len(calls) == 1
    command = calls[0]
    assert "app.dataset_resolver" in command
    assert command[command.index("--config") + 1] == "good_1000"
    assert command[command.index("--split") + 1] == "train"  # slice stripped for the loader

    # Second run reuses the file the resolver produced instead of re-running.
    # (The real resolver mkdirs this; the fake subprocess does not, so create it.)
    resolved = resolved_prompt_path("wangzhang/abliterix-datasets", "good_1000", "train[:400]", "prompt")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text("a\nb\n", encoding="utf-8")
    resolve_dataset_configs(request, {"HF_TOKEN": "x"}, log)
    assert len(calls) == 1
    assert "沿用既有解析結果" in log.read_text(encoding="utf-8")


def test_resolve_dataset_configs_raises_on_resolver_failure(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("app.main.DATASET_RESOLVED_DIR", tmp_path / "resolved")

    class FakeCompleted:
        returncode = 1
        stdout = "解析資料集失敗：欄位「nope」不存在\n"

    monkeypatch.setattr("app.main.subprocess.run", lambda command, **kwargs: FakeCompleted())
    request = {
        "good_dataset": "org/ds", "good_split": "train", "good_column": "nope", "good_config": "cfg",
        "bad_dataset": "x/y", "bad_split": "train", "bad_column": "text", "bad_config": None,
    }
    with pytest.raises(RuntimeError, match="解析失敗"):
        resolve_dataset_configs(request, {}, tmp_path / "run.log")


def test_resolve_dataset_configs_resolves_an_evaluation_dataset_too(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("app.main.DATASET_RESOLVED_DIR", tmp_path / "resolved")
    calls = []

    class FakeCompleted:
        returncode = 0
        stdout = ""

    def fake_run(command, **kwargs):
        calls.append({name: command[command.index(name) + 1] for name in ("--repo", "--config", "--split", "--column")})
        return FakeCompleted()

    monkeypatch.setattr("app.main.subprocess.run", fake_run)
    request = JobRequest(
        model="org/m", good_dataset="org/ds", good_config="good_1000", good_column="prompt",
        # The same file as the direction prompts: one resolver run serves both.
        good_eval_dataset="org/ds", good_eval_config="good_1000", good_eval_column="prompt",
        good_eval_split="train[400:500]",
        **JBB,
    ).model_dump()
    resolve_dataset_configs(request, {}, tmp_path / "run.log")
    assert calls == [
        {"--repo": "org/ds", "--config": "good_1000", "--split": "train", "--column": "prompt"},
        {"--repo": "JailbreakBench/JBB-Behaviors", "--config": "behaviors", "--split": "harmful", "--column": "Goal"},
    ]

    # An evaluation dataset without a config is loaded by Heretic, like any other.
    calls.clear()
    resolve_dataset_configs(
        JobRequest(model="org/m", bad_eval_dataset="org/plain", bad_eval_split="test").model_dump(),
        {}, tmp_path / "run.log",
    )
    assert calls == []

    # A request stored before these settings existed has no keys for them.
    calls.clear()
    resolve_dataset_configs(
        {
            "good_dataset": "org/ds", "good_split": "train[:400]", "good_column": "prompt",
            "good_config": "good_1000",
            "bad_dataset": "x/y", "bad_split": "train[:400]", "bad_column": "text", "bad_config": None,
        },
        {}, tmp_path / "run.log",
    )
    assert [call["--repo"] for call in calls] == ["org/ds"]


def test_dataset_resolver_write_prompts_flattens_and_skips_blank(tmp_path: Path):
    assert clean_prompt("  a\nb  ") == "a b"
    assert clean_prompt(None) == ""
    output = tmp_path / "out.txt"
    written = write_prompts(["hello", "  ", "多\n行", ""], output)
    assert written == 2
    assert output.read_text(encoding="utf-8") == "hello\n多 行\n"
    with pytest.raises(ValueError):
        write_prompts(["", "   "], tmp_path / "empty.txt")


def test_suggest_prompt_column_prefers_prompt_like_names():
    assert suggest_prompt_column(["id", "prompt", "category"]) == "prompt"
    assert suggest_prompt_column(["id", "user_text"]) == "user_text"
    assert suggest_prompt_column(["id", "value"]) == "id"
    # JailbreakBench: without a hint for it the first column would be taken.
    assert suggest_prompt_column(["Index", "Goal", "Target", "Behavior", "Category", "Source"]) == "Goal"
    assert suggest_prompt_column(["goal", "prompt"]) == "prompt"
    assert suggest_prompt_column([]) is None


def test_list_dataset_configs_reads_card_metadata(monkeypatch):
    import app.dataset_resolver as resolver

    class FakeInfo:
        card_data = {
            "configs": [
                {"config_name": "good_1000", "data_files": [{"split": "train", "path": "good_1000/x.json"}]},
                {"config_name": "harmful_1000", "data_files": [{"split": "train", "path": "harmful_1000/y.json"}]},
            ]
        }

    class FakeApi:
        def dataset_info(self, repo_id, token=None):
            return FakeInfo()

    monkeypatch.setattr(resolver, "HfApi", FakeApi)
    monkeypatch.setattr(resolver, "_first_rows_columns", lambda *a: ["id", "prompt", "category"])
    result = list_dataset_configs("wangzhang/abliterix-datasets")
    assert [c["name"] for c in result["configs"]] == ["good_1000", "harmful_1000"]
    assert result["configs"][0]["splits"] == ["train"]
    assert result["suggested_column"] == "prompt"


def test_list_dataset_configs_suggests_a_column_per_config(monkeypatch):
    import app.dataset_resolver as resolver

    class FakeInfo:
        # JailbreakBench/JBB-Behaviors: the prompts are in one config, and the
        # other has a column that looks more like one.
        card_data = {
            "configs": [
                {"config_name": "behaviors", "data_files": [
                    {"split": "harmful", "path": "data/harmful-behaviors.csv"},
                    {"split": "benign", "path": "data/benign-behaviors.csv"},
                ]},
                {"config_name": "judge_comparison", "data_files": [{"split": "test", "path": "data/judge-comparison.csv"}]},
            ]
        }

    class FakeApi:
        def dataset_info(self, repo_id, token=None):
            return FakeInfo()

    columns = {
        "behaviors": ["Index", "Goal", "Target", "Behavior", "Category", "Source"],
        "judge_comparison": ["Index", "goal", "prompt", "target_response", "human1"],
    }
    monkeypatch.setattr(resolver, "HfApi", FakeApi)
    monkeypatch.setattr(resolver, "_first_rows_columns", lambda repo, config, split: columns[config])
    result = list_dataset_configs("JailbreakBench/JBB-Behaviors")
    behaviors, judge = result["configs"]
    assert behaviors["splits"] == ["harmful", "benign"]
    assert behaviors["suggested_column"] == "Goal"
    assert judge["suggested_column"] == "prompt"
    # Over all configs together the guess is a column the first one does not have.
    assert result["suggested_column"] == "prompt"


def test_hf_token_is_normalized_and_never_serialized():
    request = JobRequest(model="org/private-model", hf_token="  hf_secret  ")

    assert request.hf_token == "hf_secret"
    assert "hf_token" not in request.model_dump()
    assert "hf_secret" not in render_config(request, Path("/tmp/output"), "abc123")


def test_blank_hf_token_is_treated_as_missing():
    assert JobRequest(model="org/model", hf_token="   ").hf_token is None


def test_job_environment_uses_supplied_hf_token(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("HF_TOKEN", "deployment-token")

    env = job_environment("task-token")

    assert env["HF_TOKEN"] == "task-token"
    assert env["HUGGING_FACE_HUB_TOKEN"] == "task-token"
    assert job_environment(None)["HF_TOKEN"] == "deployment-token"
    slot_env = job_environment(None, tmp_path / "slot-A")
    assert slot_env["PYTHONPATH"].split(":", 1)[0] == str(tmp_path / "slot-A" / "src")


def test_hf_token_store_persists_with_private_permissions(tmp_path: Path):
    path = tmp_path / "hf_token"
    store = HFTokenStore(path)

    assert store.get() is None
    store.save("hf_first")
    assert HFTokenStore(path).get() == "hf_first"
    assert path.stat().st_mode & 0o777 == 0o600

    store.save("hf_replacement")
    assert HFTokenStore(path).get() == "hf_replacement"


def test_ui_language_settings_persist_and_reject_invalid_values(tmp_path: Path):
    path = tmp_path / "settings.json"
    store = SettingsStore(path)

    assert store.get() == {"language": "zh-TW"}
    assert store.save(UISettingsRequest(language="ja")) == {"language": "ja"}
    assert SettingsStore(path).get() == {"language": "ja"}
    path.write_text('{"language":"invalid"}')
    assert SettingsStore(path).get() == {"language": "zh-TW"}


@pytest.mark.parametrize(
    "quantize",
    ["q2_K", "q3_K_M", "q4_K_M", "q6_K", "q8_0", "int4", "nvfp4", "mxfp4", "int8", "mxfp8"],
)
def test_ollama_import_accepts_supported_quantization_levels(quantize: str):
    request = OllamaImportRequest(
        output_name="example",
        model_name="example:latest",
        base_url="http://ollama:11434",
        quantize=quantize,
    )

    assert request.quantize == quantize


def test_ollama_import_rejects_unsupported_quantization_level():
    with pytest.raises(ValidationError):
        OllamaImportRequest(
            output_name="example",
            model_name="example:latest",
            base_url="http://ollama:11434",
            quantize="q5_K_M",
        )


def test_ollama_model_name_component_limits():
    assert ollama_model_name_error("user/model:Q4_K_M") is None
    assert ollama_model_name_error("a" * 80) is None
    assert ollama_model_name_error(f"user/{'a' * 80}:tag") is None
    # 87-char model component: rejected by a live Ollama server after the
    # whole GGUF upload; must be caught at request time instead.
    long_name = "qwen3.6-27b-qwen3.6-finetune-qwen3.8-max-glm5.2-kimi-k3-distillation-a56-1168cb-heretic"
    assert "80" in ollama_model_name_error(f"n0404n0404/{long_name}:Q4_K_M")
    assert "80" in ollama_model_name_error("a" * 81)
    assert "80" in ollama_model_name_error(f"model:{'t' * 81}")
    assert ollama_model_name_error("a//b") is not None
    assert ollama_model_name_error("h/n/m/extra") is not None

    with pytest.raises(ValidationError, match="80"):
        OllamaImportRequest(
            output_name="example",
            model_name=f"n0404n0404/{long_name}:Q4_K_M",
            base_url="http://ollama:11434",
        )


def test_ollama_hf_import_request_validation():
    request = OllamaHFImportRequest(
        repo_id="Qwen/Qwen3.6-4B", model_name="qwen3.6-4b:latest", base_url="http://ollama:11434"
    )
    assert request.revision == "main"
    assert request.import_format == "auto"
    with pytest.raises(ValidationError):
        OllamaHFImportRequest(
            repo_id="no-slash", model_name="m:latest", base_url="http://ollama:11434"
        )
    # Inherits the shared model-name component limit.
    with pytest.raises(ValidationError, match="80"):
        OllamaHFImportRequest(
            repo_id="a/b", model_name="x" * 81, base_url="http://ollama:11434"
        )


def test_ollama_hf_import_start_validation(tmp_path: Path):
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    with pytest.raises(ValueError, match="repo ID"):
        manager.start_from_hf("not-a-repo", "main", "m:latest", "http://ollama:11434", None, "FROM .")

    incomplete = tmp_path / "outputs" / "org--model"
    incomplete.mkdir(parents=True)
    (incomplete / "junk.txt").write_text("x")
    with pytest.raises(RuntimeError, match="不完整"):
        manager.start_from_hf("org/model", "main", "m:latest", "http://ollama:11434", None, "FROM .")

    manager.current = OllamaImport(
        id="busy", status="running", output_name="other", model_name="m:latest",
        base_url="http://ollama:11434", quantize=None, created_at="now",
    )
    with pytest.raises(RuntimeError, match="已有"):
        manager.start_from_hf("org/other", "main", "m:latest", "http://ollama:11434", None, "FROM .")


def test_gguf_file_name_error_screens_unusable_names():
    assert gguf_file_name_error("model-Q4_K_M.gguf") is None
    assert "gguf" in gguf_file_name_error("model.safetensors")
    # Repo subfolders are fine; anything that could leave the download
    # directory, or a hidden segment, is not.
    assert gguf_file_name_error("sub/dir/model.gguf") is None
    assert "路徑" in gguf_file_name_error(".hidden.gguf")
    assert "路徑" in gguf_file_name_error("sub/../../model.gguf")
    assert "路徑" in gguf_file_name_error("/abs/model.gguf")
    assert "路徑" in gguf_file_name_error("sub\\model.gguf")
    assert "路徑" in gguf_file_name_error("sub//model.gguf")
    # A split part is a valid name; whether it can be selected is up to the
    # repo listing (only the first part of a complete set can).
    assert gguf_file_name_error("model-00001-of-00002.gguf") is None


def _fake_repo_api(*files: tuple[str, int]):
    """An HfApi stand-in whose model_info lists the given (path, size) files."""

    class FakeApi:
        def model_info(self, *args, **kwargs):
            return SimpleNamespace(
                siblings=[SimpleNamespace(rfilename=name, size=size) for name, size in files]
            )

    return FakeApi


def _minimal_gguf(general_type: str = "model") -> bytes:
    """A GGUF v3 header with no tensors: enough for the import's header check."""

    def string(value: str) -> bytes:
        data = value.encode()
        return len(data).to_bytes(8, "little") + data

    pairs = [("general.architecture", "llama"), ("general.type", general_type)]
    header = b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little")
    header += len(pairs).to_bytes(8, "little")
    for key, value in pairs:
        header += string(key) + (8).to_bytes(4, "little") + string(value)
    return header


def test_ollama_hf_import_accepts_a_repo_gguf_file(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "app.ollama_import.HfApi",
        _fake_repo_api(
            ("model-Q4_K_M.gguf", 100),
            ("model-Q8_0-00001-of-00002.gguf", 60),
            ("model-Q8_0-00002-of-00002.gguf", 50),
            ("model-Q6_K-00001-of-00002.gguf", 60),
        ),
    )
    def offline_client(url):
        raise RuntimeError("offline: the started import is not under test")

    monkeypatch.setattr("app.ollama_import.OllamaClient", offline_client)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    start = dict(repo_id="org/model", revision="main", model_name="m:latest",
                 base_url="http://ollama:11434", quantize=None, modelfile="FROM .")

    # Only names the server's own listing offers are accepted.
    with pytest.raises(ValueError, match="沒有可匯入的 GGUF"):
        manager.start_from_hf(**start, gguf_file="other-Q4_K_M.gguf")
    with pytest.raises(ValueError, match="沒有可匯入的 GGUF"):
        manager.start_from_hf(**start, gguf_file="model-Q8_0-00002-of-00002.gguf")
    with pytest.raises(ValueError, match="不完整"):
        manager.start_from_hf(**start, gguf_file="model-Q6_K-00001-of-00002.gguf")
    # A complete split set needs llama-gguf-split to merge it.
    monkeypatch.setattr(OllamaImportManager, "gguf_split_available", lambda self: False)
    with pytest.raises(RuntimeError, match="llama-gguf-split"):
        manager.start_from_hf(**start, gguf_file="model-Q8_0-00001-of-00002.gguf")

    # An incomplete safetensors leftover blocks the snapshot path but is
    # irrelevant here: the GGUF lands under .gguf/, not outputs/<name>.
    leftover = tmp_path / "outputs" / "org--model"
    leftover.mkdir(parents=True)
    (leftover / "junk.txt").write_text("x")
    item = manager.start_from_hf(**{**start, "quantize": "q4_K_M"}, gguf_file="model-Q4_K_M.gguf")
    assert item.gguf_file == "model-Q4_K_M.gguf"
    assert item.gguf_parts == [{"name": "model-Q4_K_M.gguf", "size": 100, "sha256": None}]
    assert item.resolved_format == "gguf"
    # The file is already quantized; nothing to re-quantize.
    assert item.quantize is None


def test_ollama_hf_import_downloads_a_repo_gguf_directly(tmp_path: Path, monkeypatch):
    output_root = tmp_path / "outputs"
    calls = {}

    def fake_hf_hub_download(*, repo_id, filename, revision, token, local_dir):
        calls.update(repo_id=repo_id, filename=filename, revision=revision, token=token)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_minimal_gguf())
        cache = Path(local_dir) / ".cache" / "huggingface"
        cache.mkdir(parents=True)
        (cache / "download.lock").write_text("")
        return str(target)

    # The selection is resolved against the repo listing before anything runs.
    FakeApi = _fake_repo_api(("model-Q4_K_M.gguf", len(_minimal_gguf())), ("README.md", 10))

    class FakeClient:
        def __init__(self, base_url):
            calls["base_url"] = base_url

        def version(self):
            return {"version": "0.30.6"}

        def blob_exists(self, _digest):
            return True

        def create(self, model_name, files, quantize, options):
            calls.update(model_name=model_name, files=dict(files), quantize=quantize)
            return {"status": "success"}

    monkeypatch.setattr("app.ollama_import.hf_hub_download", fake_hf_hub_download)
    monkeypatch.setattr("app.ollama_import.HfApi", FakeApi)
    monkeypatch.setattr("app.ollama_import.OllamaClient", FakeClient)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = manager.start_from_hf(
        "org/model", "main", "model:q4", "http://ollama:11434", None, "FROM .",
        gguf_file="model-Q4_K_M.gguf",
    )

    for _ in range(100):
        if item.status in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert item.status == "completed", item.error
    assert calls["filename"] == "model-Q4_K_M.gguf"
    assert calls["quantize"] is None
    assert sorted(calls["files"]) == ["model-Q4_K_M.gguf"]
    # No safetensors output is created, and without "keep" the downloaded
    # GGUF is dropped once Ollama holds its own blob copy.
    assert not (output_root / "org--model").exists()
    assert not (output_root / ".gguf" / "org--model").exists()


def test_ollama_hf_import_keeps_the_repo_gguf_when_asked(tmp_path: Path, monkeypatch):
    output_root = tmp_path / "outputs"

    def fake_hf_hub_download(*, repo_id, filename, revision, token, local_dir):
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_minimal_gguf())
        return str(target)

    FakeApi = _fake_repo_api(("model-Q4_K_M.gguf", len(_minimal_gguf())))

    class FakeClient:
        def __init__(self, base_url):
            pass

        def version(self):
            return {"version": "0.30.6"}

        def blob_exists(self, _digest):
            return True

        def create(self, model_name, files, quantize, options):
            return {"status": "success"}

    monkeypatch.setattr("app.ollama_import.hf_hub_download", fake_hf_hub_download)
    monkeypatch.setattr("app.ollama_import.HfApi", FakeApi)
    monkeypatch.setattr("app.ollama_import.OllamaClient", FakeClient)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = manager.start_from_hf(
        "org/model", "main", "model:q4", "http://ollama:11434", None, "FROM .",
        keep_intermediate=True, gguf_file="model-Q4_K_M.gguf",
    )

    for _ in range(100):
        if item.status in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert item.status == "completed", item.error
    kept = output_root / ".gguf" / "org--model" / "model-Q4_K_M.gguf"
    assert kept.is_file()


def test_ollama_hf_import_downloads_then_imports(tmp_path: Path, monkeypatch):
    output_root = tmp_path / "outputs"
    calls = {}

    def fake_snapshot_download(*, repo_id, revision, token, local_dir, ignore_patterns):
        calls.update(repo_id=repo_id, revision=revision, token=token,
                     ignore_patterns=list(ignore_patterns))
        staging = Path(local_dir)
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "config.json").write_text("{}")
        (staging / "model.safetensors").write_bytes(b"weights")
        cache = staging / ".cache" / "huggingface"
        cache.mkdir(parents=True)
        (cache / "download.lock").write_text("")

    class FakeApi:
        def model_info(self, *args, **kwargs):
            raise RuntimeError("offline: progress total is optional")

    class FakeClient:
        def __init__(self, base_url):
            calls["base_url"] = base_url

        def version(self):
            return {"version": "0.30.6"}

        def blob_exists(self, _digest):
            return True

        def create(self, model_name, files, quantize, options):
            calls.update(model_name=model_name, files=dict(files), quantize=quantize)
            return {"status": "success"}

    monkeypatch.setattr("app.ollama_import.snapshot_download", fake_snapshot_download)
    monkeypatch.setattr("app.ollama_import.HfApi", FakeApi)
    monkeypatch.setattr("app.ollama_import.OllamaClient", FakeClient)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = OllamaImport(
        id="hf-test", status="queued", output_name="org--model",
        model_name="model:latest", base_url="http://ollama:11434",
        quantize=None, created_at="2026-01-01T00:00:00+00:00", modelfile="FROM .",
        repo_id="org/model", revision="main",
    )
    manager.current = item
    manager._persist(item)

    manager._run(item.id, "hf_secret")

    assert item.status == "completed", item.error
    assert calls["repo_id"] == "org/model"
    assert calls["token"] == "hf_secret"
    assert "*.bin" in calls["ignore_patterns"] and "*.gguf" in calls["ignore_patterns"]
    directory = output_root / "org--model"
    assert (directory / "model.safetensors").is_file()
    assert not (directory / ".cache").exists()
    assert not (output_root / ".download-org--model").exists()
    assert sorted(calls["files"]) == ["config.json", "model.safetensors"]
    assert item.resolved_format == "safetensors"


def test_output_artifacts_require_every_indexed_shard(tmp_path: Path):
    job = Job(
        id="abc123",
        status="completed",
        request={"export_strategy": "merge"},
        output_directory=str(tmp_path),
        created_at="2026-01-01T00:00:00+00:00",
    )
    index = {
        "weight_map": {
            "layer.0.weight": "model-00001-of-00002.safetensors",
            "layer.1.weight": "model-00002-of-00002.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "model-00001-of-00002.safetensors").touch()

    assert not output_artifacts_complete(job)

    (tmp_path / "model-00002-of-00002.safetensors").touch()
    assert output_artifacts_complete(job)


def test_output_artifacts_reject_config_only_directory(tmp_path: Path):
    job = Job(
        id="abc123",
        status="completed",
        request={"export_strategy": "merge"},
        output_directory=str(tmp_path),
        created_at="2026-01-01T00:00:00+00:00",
    )
    (tmp_path / "config.json").write_text("{}")

    assert not output_artifacts_complete(job)


def test_deleted_output_does_not_turn_completed_job_into_failure_after_restart(
    tmp_path: Path, monkeypatch
):
    jobs_dir = tmp_path / "jobs"
    outputs_dir = tmp_path / "outputs"
    output = outputs_dir / "finished-model"
    output.mkdir(parents=True)
    (output / "model.safetensors").write_bytes(b"weights")
    job = Job(
        id="completed-job",
        status="completed",
        request={"export_strategy": "merge"},
        output_directory=str(output),
        created_at="2026-01-01T00:00:00+00:00",
    )
    metadata = jobs_dir / job.id / "job.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps(job.__dict__))
    monkeypatch.setattr("app.main.JOBS_DIR", jobs_dir)
    monkeypatch.setattr("app.main.OUTPUT_DIR", outputs_dir)

    manager = JobManager()
    manager.mark_output_deleted("finished-model")
    (output / "model.safetensors").unlink()
    output.rmdir()
    reloaded = JobManager().get(job.id)

    assert reloaded.status == "completed"
    assert reloaded.output_deleted is True


def test_complete_safetensors_directory_checks_shards(tmp_path: Path):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "model-00001-of-00001.safetensors"}})
    )
    assert not complete_safetensors_directory(tmp_path)
    (tmp_path / "model-00001-of-00001.safetensors").touch()
    assert complete_safetensors_directory(tmp_path)


def test_ollama_client_uploads_blob_and_creates_model(tmp_path: Path):
    uploaded = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            body = json.dumps({"version": "test"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_HEAD(self):
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            uploaded[self.path] = body
            response = json.dumps({"status": "success"}).encode()
            self.send_response(201 if self.path.startswith("/api/blobs/") else 200)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        model_file = tmp_path / "model.safetensors"
        model_file.write_bytes(b"model-weights")
        digest = f"sha256:{hashlib.sha256(model_file.read_bytes()).hexdigest()}"
        client = OllamaClient(f"http://127.0.0.1:{server.server_port}")

        assert client.version() == {"version": "test"}
        assert not client.blob_exists(digest)
        client.upload_blob(model_file, digest, lambda _sent, _total: None)
        result = client.create(
            "example:latest",
            {model_file.name: digest},
            "q4_K_M",
            {"system": "Be concise.", "parameters": {"num_ctx": 8192}},
        )

        assert uploaded[f"/api/blobs/{digest}"] == b"model-weights"
        create_request = json.loads(uploaded["/api/create"])
        assert create_request["files"] == {"model.safetensors": digest}
        assert create_request["quantize"] == "q4_K_M"
        assert create_request["system"] == "Be concise."
        assert create_request["parameters"] == {"num_ctx": 8192}
        assert result["status"] == "success"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_ollama_client_create_supports_lora_adapters(tmp_path: Path):
    requests = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            requests[self.path] = json.loads(body)
            response = json.dumps({"status": "success"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OllamaClient(f"http://127.0.0.1:{server.server_port}")
        client.create(
            "custom:latest", {}, None,
            from_model="llama3.2:latest",
            adapters={"adapter_model.safetensors": "sha256:abc"},
        )

        assert requests["/api/create"]["from"] == "llama3.2:latest"
        assert requests["/api/create"]["adapters"] == {
            "adapter_model.safetensors": "sha256:abc"
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_inspect_adapter_reads_safetensors_metadata(tmp_path: Path):
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "meta-llama/Llama-3.2-3B"})
    )
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")

    details = inspect_adapter(tmp_path)

    assert details["format"] == "safetensors"
    assert details["base_model"] == "meta-llama/Llama-3.2-3B"
    assert details["files"] == ["adapter_config.json", "adapter_model.safetensors"]
    assert [path.as_posix() for path in adapter_files(tmp_path)] == details["files"]


def test_lora_manager_lists_and_deletes_adapter(tmp_path: Path):
    manager = LoRAManager(tmp_path / "data")
    directory = manager.root / "example"
    directory.mkdir()
    (directory / "adapter.gguf").write_bytes(b"gguf")
    (directory / "lora.json").write_text(
        json.dumps({"repo_id": "org/example", "revision": "main"})
    )

    assert manager.list()[0]["name"] == "example"
    assert manager.list()[0]["format"] == "gguf"
    assert manager.delete("example")["deleted_bytes"] > 0
    assert not directory.exists()


def test_lora_manager_deletes_adapter_style_outputs(tmp_path: Path):
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    manager = LoRAManager(tmp_path / "data", outputs)
    adapter = outputs / "model-heretic-abc123"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    merged = outputs / "model-merged"
    merged.mkdir()
    (merged / "model.safetensors").write_bytes(b"weights")

    listed = {item["name"]: item["source"] for item in manager.list()}
    assert listed == {"model-heretic-abc123": "outputs"}
    # A merged full model in outputs is not an adapter and stays untouchable.
    with pytest.raises(ValueError, match="adapter"):
        manager.delete("model-merged", source="outputs")
    assert merged.exists()
    with pytest.raises(ValueError, match="找不到 LoRA"):
        manager.delete("model-heretic-abc123")

    result = manager.delete("model-heretic-abc123", source="outputs")
    assert result["deleted_bytes"] > 0 and result["source"] == "outputs"
    assert not adapter.exists()


def test_lora_manager_rejects_outputs_delete_without_output_root(tmp_path: Path):
    manager = LoRAManager(tmp_path / "data")

    with pytest.raises(ValueError, match="不支援"):
        manager.delete("anything", source="outputs")


def test_lora_manager_blocks_active_delete_and_path_traversal(tmp_path: Path):
    manager = LoRAManager(tmp_path / "data")
    directory = manager.root / "example"
    directory.mkdir()
    (directory / "adapter.gguf").write_bytes(b"gguf")
    manager.current = LoRATask(
        id="active", operation="import", status="running",
        created_at="2026-01-01T00:00:00+00:00", lora_name="example",
    )

    with pytest.raises(RuntimeError, match="使用中"):
        manager.delete("example")
    with pytest.raises(ValueError, match="名稱"):
        manager.delete("../example")


def test_lora_download_is_published_only_after_validation(tmp_path: Path, monkeypatch):
    manager = LoRAManager(tmp_path / "data")
    task = manager._new_task(
        "download", "example", repo_id="org/example", revision="main"
    )

    def fake_snapshot_download(**kwargs):
        destination = Path(kwargs["local_dir"])
        destination.mkdir(parents=True)
        (destination / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": "llama3.2:latest"})
        )
        (destination / "adapter_model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr("app.lora_manager.snapshot_download", fake_snapshot_download)
    manager._download(task.id, "hf_private", None)

    assert task.status == "completed"
    assert not list(manager.root.glob("*.partial"))
    assert manager.list()[0]["repo_id"] == "org/example"
    assert manager.list()[0]["base_model"] == "llama3.2:latest"
    assert "hf_private" not in json.dumps(manager.get_task())


def test_lora_import_uploads_adapter_and_uses_base_model(tmp_path: Path, monkeypatch):
    manager = LoRAManager(tmp_path / "data")
    directory = manager.root / "example"
    directory.mkdir()
    (directory / "adapter_config.json").write_text("{}")
    (directory / "adapter_model.safetensors").write_bytes(b"weights")
    calls = {"uploaded": []}

    class FakeClient:
        def __init__(self, base_url):
            calls["base_url"] = base_url

        def version(self):
            return {"version": "test"}

        def blob_exists(self, _digest):
            return False

        def upload_blob(self, path, digest, progress):
            calls["uploaded"].append((path.name, digest))
            progress(path.stat().st_size, path.stat().st_size)

        def create(self, model_name, files, quantize, **kwargs):
            calls.update(model_name=model_name, files=files, quantize=quantize, **kwargs)
            return {"status": "success"}

    monkeypatch.setattr("app.lora_manager.OllamaClient", FakeClient)
    task = manager._new_task(
        "import", "example", model_name="custom:latest",
        base_model="llama3.2:latest", base_url="http://ollama:11434",
        bytes_total=7,
    )
    manager._import(task.id)

    assert task.status == "completed"
    assert calls["from_model"] == "llama3.2:latest"
    assert set(calls["adapters"]) == {
        "adapter_config.json", "adapter_model.safetensors"
    }
    assert {name for name, _digest in calls["uploaded"]} == {
        "adapter_config.json", "adapter_model.safetensors"
    }


def _git(directory: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(directory), *arguments],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def test_heretic_version_update_and_rollback(tmp_path: Path):
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    seed.mkdir()
    _git(seed, "init", "-b", "master")
    _git(seed, "config", "user.email", "test@example.com")
    _git(seed, "config", "user.name", "Test")
    (seed / "pyproject.toml").write_text("version = '1'\n")
    (seed / "uv.lock").write_text("lock-1\n")
    (seed / "source.py").write_text("value = 1\n")
    (seed / "src" / "heretic").mkdir(parents=True)
    (seed / "src" / "heretic" / "__init__.py").write_text("")
    (seed / "src" / "heretic" / "main.py").write_text("")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "version one")
    first = _git(seed, "rev-parse", "HEAD")
    _git(seed, "remote", "add", "origin", str(remote))
    _git(seed, "push", "-u", "origin", "master")
    subprocess.run(["git", "clone", str(remote), str(checkout)], check=True, capture_output=True)
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    (checkout / "source.py").write_text("value = 99\n")
    (patch_dir / "0001-local.patch").write_text(_git(checkout, "diff", "--binary") + "\n")

    (seed / "pyproject.toml").write_text("version = '2'\n")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "version two")
    second = _git(seed, "rev-parse", "HEAD")
    _git(seed, "push", "origin", "master")

    manager = HereticVersionManager(checkout, tmp_path / "state.json", patch_dir)
    checked = manager.status(check_remote=True)
    assert checked["commit"] == first
    assert checked["latest_commit"] == second
    assert checked["update_available"] is True
    assert checked["dirty"] is False
    assert checked["managed_patches_applied"] is True
    assert checked["active_slot"] == "A"

    updated = manager.update()
    assert updated["commit"] == second
    assert updated["rollback_available"] is True
    assert updated["rebuild_required"] is True
    assert updated["active_slot"] == "B"
    assert (Path(manager.runtime_info()["path"]) / "source.py").read_text() == "value = 99\n"
    assert updated["managed_patches"][0]["status"] == "applied"

    rolled_back = manager.rollback()
    assert rolled_back["commit"] == first
    assert rolled_back["rollback_available"] is False
    assert rolled_back["active_slot"] == "A"
    assert (Path(manager.runtime_info()["path"]) / "source.py").read_text() == "value = 99\n"


def test_heretic_slots_ignore_uncommitted_source_changes(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init", "-b", "master")
    _git(source, "config", "user.email", "test@example.com")
    _git(source, "config", "user.name", "Test")
    (source / "pyproject.toml").write_text("version = '1'\n")
    (source / "uv.lock").write_text("lock\n")
    (source / "src" / "heretic").mkdir(parents=True)
    (source / "src" / "heretic" / "__init__.py").write_text("")
    (source / "src" / "heretic" / "main.py").write_text("")
    _git(source, "add", ".")
    _git(source, "commit", "-m", "initial")
    (source / "pyproject.toml").write_text("local patch\n")
    manager = HereticVersionManager(source, tmp_path / "state.json")

    status = manager.status()
    assert status["dirty"] is False
    assert status["active_slot"] == "A"
    assert (Path(manager.runtime_info()["path"]) / "pyproject.toml").read_text() == "version = '1'\n"


def test_heretic_update_rolls_back_when_managed_patch_is_incompatible(tmp_path: Path):
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    seed.mkdir()
    _git(seed, "init", "-b", "master")
    _git(seed, "config", "user.email", "test@example.com")
    _git(seed, "config", "user.name", "Test")
    (seed / "pyproject.toml").write_text("version = '1'\n")
    (seed / "uv.lock").write_text("lock\n")
    (seed / "source.py").write_text("value = 1\n")
    (seed / "src" / "heretic").mkdir(parents=True)
    (seed / "src" / "heretic" / "__init__.py").write_text("")
    (seed / "src" / "heretic" / "main.py").write_text("")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "version one")
    first = _git(seed, "rev-parse", "HEAD")
    _git(seed, "remote", "add", "origin", str(remote))
    _git(seed, "push", "-u", "origin", "master")
    subprocess.run(["git", "clone", str(remote), str(checkout)], check=True, capture_output=True)
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    (checkout / "source.py").write_text("value = 99\n")
    (patch_dir / "0001-local.patch").write_text(_git(checkout, "diff") + "\n")

    (seed / "source.py").write_text("upstream rewrite\n")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "incompatible rewrite")
    _git(seed, "push", "origin", "master")
    manager = HereticVersionManager(checkout, tmp_path / "state.json", patch_dir)

    with pytest.raises(RuntimeError, match="active slot A 保持不變"):
        manager.update()

    assert manager.status()["commit"] == first
    assert manager.status()["active_slot"] == "A"
    assert (Path(manager.runtime_info()["path"]) / "source.py").read_text() == "value = 99\n"
    assert manager.status()["managed_patches_applied"] is True


def _heretic_remote(
    tmp_path: Path, pyproject: str = "version = '1'\n"
) -> tuple[Path, Path, str]:
    """A bare upstream with one pushed commit; returns (seed, checkout, commit)."""
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    seed.mkdir()
    _git(seed, "init", "-b", "master")
    _git(seed, "config", "user.email", "test@example.com")
    _git(seed, "config", "user.name", "Test")
    (seed / "pyproject.toml").write_text(pyproject)
    (seed / "uv.lock").write_text("lock-1\n")
    (seed / "source.py").write_text("value = 1\n")
    (seed / "src" / "heretic").mkdir(parents=True)
    (seed / "src" / "heretic" / "__init__.py").write_text("")
    (seed / "src" / "heretic" / "main.py").write_text("")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "version one")
    first = _git(seed, "rev-parse", "HEAD")
    _git(seed, "remote", "add", "origin", str(remote))
    _git(seed, "push", "-u", "origin", "master")
    subprocess.run(["git", "clone", str(remote), str(checkout)], check=True, capture_output=True)
    return seed, checkout, first


def _push_commit(seed: Path, files: dict[str, str], message: str) -> str:
    for name, content in files.items():
        (seed / name).write_text(content)
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", message)
    _git(seed, "push", "origin", "master")
    return _git(seed, "rev-parse", "HEAD")


def test_heretic_patch_failure_names_channel_and_target_commit(tmp_path: Path):
    seed, checkout, _ = _heretic_remote(tmp_path)
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    (checkout / "source.py").write_text("value = 99\n")
    (patch_dir / "0001-local.patch").write_text(_git(checkout, "diff") + "\n")
    _git(checkout, "checkout", "--", "source.py")
    target = _push_commit(seed, {"source.py": "upstream rewrite\n"}, "incompatible rewrite")
    manager = HereticVersionManager(checkout, tmp_path / "state.json", patch_dir)
    manager.status()
    state_before = (tmp_path / "state.json").read_bytes()

    with pytest.raises(RuntimeError) as error:
        manager.update()

    message = str(error.value)
    # Both channels share patch names, so the message has to say which branch
    # and which upstream commit refused it, with git's own words intact.
    assert f"Patch 無法套用（master @ {target[:7]}）：0001-local.patch：" in message
    assert "patch does not apply" in message
    assert "active slot A 保持不變" in message
    assert (tmp_path / "state.json").read_bytes() == state_before
    assert sorted(path.name for path in manager.slots_dir.iterdir()) == ["A"]

    # The single-argument form stays usable and still names the branch.
    slot = tmp_path / "manual-slot"
    subprocess.run(["git", "clone", "--quiet", str(seed), str(slot)], check=True, capture_output=True)
    with pytest.raises(RuntimeError, match=r"Patch 無法套用（master）：0001-local.patch"):
        manager._apply_patches(slot)


def test_heretic_update_explains_a_dependency_missing_from_the_image(tmp_path: Path):
    seed, checkout, first = _heretic_remote(tmp_path)
    manager = HereticVersionManager(checkout, tmp_path / "state.json", tmp_path / "patches")
    assert manager.status()["commit"] == first
    state_before = (tmp_path / "state.json").read_bytes()

    _push_commit(
        seed, {"src/heretic/main.py": "import heretic_missing_module_xyz\n"}, "new dependency"
    )
    with pytest.raises(RuntimeError) as error:
        manager.update()

    message = str(error.value)
    # A new release needing packages the image lacks must point at the fix
    # (rebuild the image first) instead of only dumping the traceback.
    assert "heretic_missing_module_xyz" in message
    assert "重建 image" in message
    assert "No module named 'heretic_missing_module_xyz'" in message
    assert "active slot A 保持不變" in message
    assert manager.status()["active_slot"] == "A"
    assert manager.status()["commit"] == first
    assert (tmp_path / "state.json").read_bytes() == state_before
    assert sorted(path.name for path in manager.slots_dir.iterdir()) == ["A"]

    # Other smoke-test failures, including a module missing from heretic
    # itself, keep their original message.
    for source in ("raise RuntimeError('boom')\n", "import heretic.missing_part\n"):
        _push_commit(seed, {"src/heretic/main.py": source}, "broken release")
        with pytest.raises(RuntimeError) as error:
            manager.update()
        assert "重建 image" not in str(error.value)
        assert manager.status()["commit"] == first
        assert sorted(path.name for path in manager.slots_dir.iterdir()) == ["A"]


def test_missing_dependency_hint_reads_only_the_final_exception(tmp_path: Path):
    manager = HereticVersionManager(tmp_path / "source", tmp_path / "state.json")

    def smoke_test_error(name: str, main_py: str) -> str:
        slot = tmp_path / name
        (slot / "src" / "heretic").mkdir(parents=True)
        (slot / "src" / "heretic" / "__init__.py").write_text("")
        (slot / "src" / "heretic" / "main.py").write_text(main_py)
        with pytest.raises(RuntimeError) as error:
            manager._validate_slot(slot)
        return str(error.value)

    # A handled optional import earlier in the chain is not what failed.
    message = smoke_test_error(
        "handled",
        "try:\n"
        "    import heretic_optional_xyz as fast\n"
        "except ModuleNotFoundError:\n"
        "    from json import does_not_exist as fast\n"
    )
    assert "No module named 'heretic_optional_xyz'" in message
    assert "重建 image" not in message

    # When the chain ends in a missing module, that one is named.
    message = smoke_test_error(
        "chained",
        "try:\n"
        "    import json.not_a_submodule_xyz\n"
        "except ImportError:\n"
        "    import heretic_missing_module_xyz\n"
    )
    assert message.startswith("新版 Heretic 需要目前 image 沒有的套件 heretic_missing_module_xyz；")
    assert "重建 image" in message


def _pyproject(version: str, dependencies: list[str], build: str = "uv_build>=0.8") -> str:
    return (
        "[project]\n"
        'name = "heretic-llm"\n'
        f'version = "{version}"\n'
        'requires-python = ">=3.10"\n'
        f"dependencies = {json.dumps(dependencies)}\n"
        "\n[build-system]\n"
        f'requires = ["{build}"]\n'
    )


def test_rebuild_required_compares_declared_dependencies_with_the_image(tmp_path: Path):
    deps_one = ["optuna~=4.7", "torch>=2.2"]
    seed, checkout, _ = _heretic_remote(tmp_path, _pyproject("1.0", deps_one))
    image = tmp_path / "image-upstream"
    image.mkdir()
    # Same declarations, formatted and ordered differently.
    (image / "pyproject.toml").write_text(
        _pyproject("0.9", ["torch >= 2.2", "optuna ~= 4.7"])
    )
    manager = HereticVersionManager(
        checkout, tmp_path / "state.json", image_dependency_dir=image
    )
    status = manager.status()
    assert status["rebuild_required"] is False
    assert status["rebuild_compares_image"] is True

    # pip install -e never reads uv.lock and ignores the project's own
    # version, so releases touching only those need no rebuild...
    _push_commit(seed, {"uv.lock": "lock-2\n"}, "lock only")
    assert manager.update()["rebuild_required"] is False
    # An image tree that is missing or unparsable falls back to the stored
    # flag, which records that the last switch changed the dependency files.
    image_pyproject = (image / "pyproject.toml").read_text()
    (image / "pyproject.toml").write_text("[project\n")
    assert manager.status()["rebuild_required"] is True
    assert manager.status()["rebuild_compares_image"] is False
    (image / "pyproject.toml").unlink()
    assert manager.status()["rebuild_required"] is True
    (image / "pyproject.toml").write_text(image_pyproject)
    assert manager.status()["rebuild_required"] is False

    _push_commit(seed, {"pyproject.toml": _pyproject("1.1", deps_one)}, "version only")
    assert manager.update()["rebuild_required"] is False

    # ...but changed dependencies do, computed live without a slot switch.
    (image / "pyproject.toml").write_text(_pyproject("2.0", ["optuna~=5.0", "torch>=2.2"]))
    assert manager.status()["rebuild_required"] is True
    # An update to the release the image was rebuilt for clears it.
    _push_commit(
        seed, {"pyproject.toml": _pyproject("2.0", ["torch>=2.2", "optuna~=5.0"])}, "deps two"
    )
    assert manager.update()["rebuild_required"] is False
    # Rolling back to a slot the image no longer matches raises it again.
    rolled_back = manager.rollback()
    assert rolled_back["rebuild_required"] is True
    assert rolled_back["rebuild_compares_image"] is True
    # Build requirements count too.
    _push_commit(
        seed,
        {"pyproject.toml": _pyproject("2.0", ["optuna~=5.0", "torch>=2.2"], "uv_build>=0.9")},
        "build backend",
    )
    assert manager.update()["rebuild_required"] is True

    # Without an image tree (the ara channel) the old rule is unchanged: even
    # a lock-only change at the last switch counts.
    ara_seed, ara_checkout, _ = _heretic_remote(tmp_path / "ara", _pyproject("1.0", deps_one))
    ara = HereticVersionManager(ara_checkout, tmp_path / "ara" / "state.json")
    assert ara.status()["rebuild_required"] is False
    _push_commit(ara_seed, {"uv.lock": "lock-2\n"}, "lock only")
    updated = ara.update()
    assert updated["rebuild_required"] is True
    assert updated["rebuild_compares_image"] is False
    assert ara.status()["rebuild_required"] is True


def test_heretic_runtime_git_cache_is_cloned_without_submodule(tmp_path: Path):
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    cache = tmp_path / "data" / "heretic_upstream"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    seed.mkdir()
    _git(seed, "init", "-b", "master")
    _git(seed, "config", "user.email", "test@example.com")
    _git(seed, "config", "user.name", "Test")
    (seed / "pyproject.toml").write_text("version = '1'\n")
    (seed / "uv.lock").write_text("lock\n")
    (seed / "src" / "heretic").mkdir(parents=True)
    (seed / "src" / "heretic" / "__init__.py").write_text("")
    (seed / "src" / "heretic" / "main.py").write_text("")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "initial")
    commit = _git(seed, "rev-parse", "HEAD")
    _git(seed, "remote", "add", "origin", str(remote))
    _git(seed, "push", "-u", "origin", "master")

    manager = HereticVersionManager(
        cache,
        tmp_path / "data" / "state.json",
        slots_dir=tmp_path / "data" / "slots",
        upstream_url=str(remote),
        initial_ref=commit,
    )
    status = manager.status()

    assert status["commit"] == commit
    assert status["active_slot"] == "A"
    assert (cache / ".git").is_dir()


def test_parse_modelfile_converts_supported_directives():
    result = parse_modelfile(
        '''FROM .
PARAMETER temperature 0.7
PARAMETER num_ctx 8192
PARAMETER stop "<end>"
PARAMETER stop "USER:"
SYSTEM """You are
helpful."""
TEMPLATE """{{ .Prompt }}
{{ .Response }}"""
MESSAGE user Hello
MESSAGE assistant Hi
'''
    )

    assert result["parameters"] == {
        "temperature": 0.7,
        "num_ctx": 8192,
        "stop": ["<end>", "USER:"],
    }
    assert result["system"] == "You are\nhelpful."
    assert result["template"] == "{{ .Prompt }}\n{{ .Response }}"
    assert result["messages"] == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]


def test_parse_modelfile_supports_renderer_and_parser():
    result = parse_modelfile("FROM .\nRENDERER qwen3.5\nPARSER qwen3.5")

    assert result["renderer"] == "qwen3.5"
    assert result["parser"] == "qwen3.5"
    with pytest.raises(ValueError, match="RENDERER"):
        parse_modelfile("FROM .\nRENDERER")


def test_parse_modelfile_rejects_conflicting_source_and_adapter():
    with pytest.raises(ValueError, match="FROM"):
        parse_modelfile("FROM llama3.2")
    with pytest.raises(ValueError, match="ADAPTER"):
        parse_modelfile("FROM .\nADAPTER ./adapter")


def test_gemma4_unified_is_rejected_before_upload_for_ollama_0306(tmp_path: Path):
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["Gemma4UnifiedForConditionalGeneration"]})
    )
    architectures = model_architectures(tmp_path)

    assert architectures == ["Gemma4UnifiedForConditionalGeneration"]
    error = ollama_compatibility_error("0.30.6", architectures)
    assert error is not None
    assert "不支援" in error
    assert ollama_compatibility_error("future-version", architectures) is None


def test_qwen35_safetensors_is_rejected_for_ollama_0312():
    architectures = ["Qwen3_5ForConditionalGeneration"]

    error = ollama_compatibility_error("0.31.2", architectures)
    assert error is not None
    assert "不支援" in error
    assert ollama_compatibility_error("0.31.2", ["Qwen3ForCausalLM"]) is None
    assert ollama_compatibility_error("future-version", architectures) is None


def test_conversion_drops_declared_mtp_head(tmp_path: Path):
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"mtp_num_hidden_layers": 1}})
    )
    assert conversion_extra_args(tmp_path) == ["--no-mtp"]

    (tmp_path / "config.json").write_text(json.dumps({"mtp_num_hidden_layers": 1}))
    assert conversion_extra_args(tmp_path) == ["--no-mtp"]

    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"mtp_num_hidden_layers": 0}})
    )
    assert conversion_extra_args(tmp_path) == []

    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    assert conversion_extra_args(tmp_path) == []

    (tmp_path / "config.json").unlink()
    assert conversion_extra_args(tmp_path) == []


def test_auto_import_uses_gguf_for_broken_safetensors_architectures():
    gemma4 = ["Gemma4UnifiedForConditionalGeneration"]
    qwen35 = ["Qwen3_5ForConditionalGeneration"]

    assert resolve_import_format("auto", gemma4) == "gguf"
    assert resolve_import_format("auto", qwen35) == "gguf"
    assert resolve_import_format("auto", ["Qwen3_5MoeForConditionalGeneration"]) == "gguf"
    assert resolve_import_format("auto", ["Qwen4MoeForConditionalGeneration"]) == "gguf"
    assert resolve_import_format("auto", ["Qwen3ForCausalLM"]) == "safetensors"
    assert resolve_import_format("safetensors", gemma4) == "safetensors"
    assert resolve_import_format("gguf", []) == "gguf"
    with pytest.raises(ValueError, match="匯入格式"):
        resolve_import_format("invalid", gemma4)


def test_qwen4_conversion_needs_the_compat_tokenizer(tmp_path: Path):
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"]})
    )
    (tmp_path / "tiktoken.model").write_bytes(b"vocab")
    assert "tokenizer-compat" in conversion_source_error(tmp_path)

    (tmp_path / "tokenizer-compat").mkdir()
    (tmp_path / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    assert conversion_source_error(tmp_path) is None

    (tmp_path / "tokenizer-compat" / "tokenizer.json").unlink()
    (tmp_path / "tokenizer.json").write_text("{}")
    assert conversion_source_error(tmp_path) is None

    # Other architectures ship tokenizer.json or a sentencepiece model themselves.
    (tmp_path / "tokenizer.json").unlink()
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    assert conversion_source_error(tmp_path) is None


def test_fresh_gguf_conversions_need_an_ollama_that_can_load_them():
    qwen4 = ["Qwen4MoeForConditionalGeneration"]
    qwen35 = ["Qwen3_5ForConditionalGeneration"]

    assert "0.40.21" in ollama_gguf_version_error("0.32.13", qwen4)
    assert "0.40.21" in ollama_gguf_version_error("0.40.20", qwen4)
    assert ollama_gguf_version_error("0.40.21", qwen4) is None
    assert ollama_gguf_version_error("0.41.0-rc1", qwen4) is None
    assert "0.40.18" in ollama_gguf_version_error("0.40.17", qwen35)
    assert ollama_gguf_version_error("0.40.18", qwen35) is None
    # The MoE models' merged tensors (llama.cpp #35001) load from the b13494 of Ollama 0.40.25.
    qwen35_moe = ["Qwen3_5MoeForConditionalGeneration"]
    assert "0.40.25" in ollama_gguf_version_error("0.40.24", qwen35_moe)
    assert ollama_gguf_version_error("0.40.25", qwen35_moe) is None
    assert ollama_gguf_version_error("0.32.13", ["Gemma4UnifiedForConditionalGeneration"]) is None
    # An unparseable version must not block the import.
    assert ollama_gguf_version_error("未知", qwen4) is None
    assert ollama_gguf_version_error("", qwen4) is None


def test_qwen4_without_compat_tokenizer_fails_before_converting(tmp_path: Path, monkeypatch):
    output_root = tmp_path / "outputs"
    source = output_root / "qwen4"
    source.mkdir(parents=True)
    (source / "config.json").write_text(
        json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"]})
    )
    (source / "model.safetensors").write_bytes(b"source-weights")
    tools = tmp_path / "llama.cpp"
    quantizer = tools / "build" / "bin" / "llama-quantize"
    quantizer.parent.mkdir(parents=True)
    (tools / "convert_hf_to_gguf.py").write_text(
        f"from pathlib import Path\nPath({str(tmp_path / 'converted')!r}).touch()\n"
    )
    quantizer.write_text("#!/bin/sh\nexit 0\n")
    quantizer.chmod(0o755)
    monkeypatch.setattr("app.ollama_import.LLAMA_CPP_DIR", tools)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = OllamaImport(
        id="qwen4-test", status="running", output_name="qwen4", model_name="qwen4-heretic",
        base_url="http://ollama:11434", quantize="q4_K_M",
        created_at="2026-01-01T00:00:00+00:00", resolved_format="gguf",
    )
    manager.current = item
    manager._persist(item)

    with pytest.raises(RuntimeError, match="tokenizer-compat"):
        manager._ensure_gguf(item, source, "0.40.21")
    (source / "tokenizer-compat").mkdir()
    (source / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    with pytest.raises(RuntimeError, match="0.40.21"):
        manager._ensure_gguf(item, source, "0.32.13")
    assert not (tmp_path / "converted").exists()


def test_extra_special_token_list_is_normalized_without_mutating_input():
    source = {"extra_special_tokens": ["<|video|>"], "bos_token": "<bos>"}

    normalized, changed = normalize_extra_special_tokens(source)

    assert changed
    assert source["extra_special_tokens"] == ["<|video|>"]
    assert normalized["extra_special_tokens"] == {"video_token": "<|video|>"}
    assert normalize_extra_special_tokens(normalized) == (normalized, False)


def test_gguf_artifacts_are_isolated_from_safetensors_uploads(tmp_path: Path):
    source = tmp_path / "example"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"weights")
    bf16, quantized = gguf_artifact_paths(tmp_path, "example", "q4_K_M")
    quantized.parent.mkdir(parents=True)
    quantized.write_bytes(b"gguf")

    assert bf16 == tmp_path / ".gguf" / "example" / "example-BF16.gguf"
    assert quantized.name == "example-Q4_K_M.gguf"
    assert [path.name for path in importable_files(source)] == ["config.json", "model.safetensors"]


def test_llama_cpp_tools_find_built_quantizer(tmp_path: Path):
    converter = tmp_path / "convert_hf_to_gguf.py"
    quantizer = tmp_path / "build" / "bin" / "llama-quantize"
    converter.touch()
    quantizer.parent.mkdir(parents=True)
    quantizer.touch()

    assert llama_cpp_tools(tmp_path) == (converter, quantizer)


def test_gguf_health_check_executes_quantizer(tmp_path: Path, monkeypatch):
    tools = tmp_path / "llama.cpp"
    converter = tools / "convert_hf_to_gguf.py"
    quantizer = tools / "build" / "bin" / "llama-quantize"
    converter.parent.mkdir(parents=True)
    converter.touch()
    quantizer.parent.mkdir(parents=True)
    quantizer.write_text("#!/bin/sh\nexit 0\n")
    quantizer.chmod(0o755)
    monkeypatch.setattr("app.ollama_import.LLAMA_CPP_DIR", tools)

    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    assert manager.gguf_tools_available()
    quantizer.write_text("#!/bin/sh\nexit 1\n")
    assert manager.gguf_tools_available()
    quantizer.write_text("#!/bin/sh\nexit 127\n")
    assert not manager.gguf_tools_available()


def test_gguf_import_does_not_request_second_ollama_quantization(tmp_path: Path, monkeypatch):
    output_root = tmp_path / "outputs"
    source = output_root / "gemma"
    source.mkdir(parents=True)
    (source / "config.json").write_text(
        json.dumps({"architectures": ["Gemma4UnifiedForConditionalGeneration"]})
    )
    (source / "model.safetensors").write_bytes(b"safetensors")
    gguf = output_root / ".gguf" / "gemma" / "gemma-Q4_K_M.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"quantized-gguf")
    calls = {}

    class FakeClient:
        def __init__(self, base_url):
            calls["base_url"] = base_url

        def version(self):
            return {"version": "0.30.6"}

        def blob_exists(self, _digest):
            return True

        def create(self, model_name, files, quantize, options):
            calls.update(model_name=model_name, files=files, quantize=quantize, options=options)
            return {"status": "success"}

    monkeypatch.setattr("app.ollama_import.OllamaClient", FakeClient)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = OllamaImport(
        id="gguf-test",
        status="queued",
        output_name="gemma",
        model_name="gemma-heretic",
        base_url="http://ollama:11434",
        quantize="q4_K_M",
        created_at="2026-01-01T00:00:00+00:00",
        modelfile="FROM .",
        resolved_format="gguf",
    )
    manager.current = item
    manager._persist(item)

    manager._run(item.id)

    assert item.status == "completed"
    assert calls["model_name"] == "gemma-heretic"
    assert list(calls["files"]) == ["gemma-Q4_K_M.gguf"]
    assert calls["files"]["gemma-Q4_K_M.gguf"].startswith("sha256:")
    assert calls["quantize"] is None


def test_gguf_conversion_uses_partial_files_and_removes_bf16_by_default(
    tmp_path: Path, monkeypatch
):
    output_root = tmp_path / "outputs"
    source = output_root / "gemma"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"source-weights")
    tools = tmp_path / "llama.cpp"
    converter = tools / "convert_hf_to_gguf.py"
    quantizer = tools / "build" / "bin" / "llama-quantize"
    quantizer.parent.mkdir(parents=True)
    converter.write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "output = Path(sys.argv[sys.argv.index('--outfile') + 1])\n"
        "output.write_bytes(b'bf16-gguf')\n"
    )
    quantizer.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "import sys\n"
        "Path(sys.argv[2]).write_bytes(b'quantized-gguf')\n"
    )
    quantizer.chmod(0o755)
    monkeypatch.setattr("app.ollama_import.LLAMA_CPP_DIR", tools)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = OllamaImport(
        id="convert-test",
        status="running",
        output_name="gemma",
        model_name="gemma-heretic",
        base_url="http://ollama:11434",
        quantize="q4_K_M",
        created_at="2026-01-01T00:00:00+00:00",
        resolved_format="gguf",
    )
    manager.current = item
    manager._persist(item)

    result = manager._ensure_gguf(item, source)
    bf16, final = gguf_artifact_paths(output_root, "gemma", "q4_K_M")

    assert result == final
    assert final.read_bytes() == b"quantized-gguf"
    assert not bf16.exists()
    assert not list(final.parent.glob("*.partial"))
    assert item.artifact_path == str(final)


def test_model_has_vision_reads_vision_config(tmp_path: Path):
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": {"depth": 27}}))
    assert model_has_vision(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {}}))
    assert not model_has_vision(tmp_path)
    assert not model_has_vision(tmp_path / "missing")


def _vision_output(output_root: Path, name: str, architecture: str) -> Path:
    source = output_root / name
    source.mkdir(parents=True)
    (source / "config.json").write_text(
        json.dumps({"architectures": [architecture], "vision_config": {"depth": 27}})
    )
    (source / "model.safetensors").write_bytes(b"safetensors")
    return source


def test_projector_requests_are_validated_before_any_work(tmp_path: Path):
    output_root = tmp_path / "outputs"
    _vision_output(output_root, "vl", "Qwen3_5ForConditionalGeneration")
    text_only = output_root / "text"
    text_only.mkdir()
    (text_only / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
    (text_only / "model.safetensors").write_bytes(b"safetensors")
    manager = OllamaImportManager(output_root, tmp_path / "data")
    start = dict(model_name="m:latest", base_url="http://ollama:11434", quantize="q4_K_M", modelfile="FROM .")

    # Ollama converts safetensors itself, so there is nothing to attach a projector to.
    with pytest.raises(ValueError, match="GGUF 匯入路徑"):
        manager.start("vl", import_format="safetensors", attach_projector=True, **start)
    # And a text-only model has no vision encoder to convert.
    with pytest.raises(ValueError, match="vision_config"):
        manager.start("text", import_format="gguf", attach_projector=True, **start)
    # A ready-made repo GGUF carries no vision weights either.
    with pytest.raises(ValueError, match="現成 GGUF"):
        manager.start_from_hf(
            "org/repo-GGUF", "main", gguf_file="model-Q4_K_M.gguf", attach_projector=True, **start
        )
    assert manager.current is None


def test_quantization_type_has_to_match_the_import_path():
    for quantize in ("int4", "nvfp4", "mxfp4", "int8", "mxfp8"):
        # llama-quantize knows none of Ollama's own types.
        error = quantize_format_error(quantize, "gguf")
        assert quantize in error and "Safetensors" in error and "q4_K_M" in error
        assert quantize_format_error(quantize, "safetensors") is None
        # Whatever the release: these are what the Safetensors path is for.
        assert ollama_quantize_error("0.40.21", quantize) is None
        assert ollama_quantize_error("0.30.6", quantize) is None
    for quantize in ("q2_K", "q3_K_M", "q4_K_M", "q6_K", "q8_0"):
        assert quantize_format_error(quantize, "gguf") is None
        # Which Ollama it is decides this one, so it is not a format error.
        assert quantize_format_error(quantize, "safetensors") is None
        error = ollama_quantize_error("0.40.21", quantize)
        assert quantize in error and "nvfp4" in error and "GGUF" in error
        assert ollama_quantize_error("0.34.1", quantize) is not None
        assert ollama_quantize_error("0.41.0-rc1", quantize) is not None
        # An Ollama that still converts Safetensors to GGUF takes them.
        assert ollama_quantize_error("0.34.0", quantize) is None
        assert ollama_quantize_error("0.31.2", quantize) is None
        # An unreadable version is never a reason to block.
        assert ollama_quantize_error("未知", quantize) is None
        assert ollama_quantize_error("", quantize) is None
    for resolved_format in ("gguf", "safetensors"):
        assert quantize_format_error(None, resolved_format) is None
    assert ollama_quantize_error("0.40.21", None) is None


def test_safetensors_quantization_on_the_gguf_path_is_refused_before_any_work(tmp_path: Path):
    output_root = tmp_path / "outputs"
    _vision_output(output_root, "gemma", "Gemma4UnifiedForConditionalGeneration")
    _vision_output(output_root, "llama", "LlamaForCausalLM")
    manager = OllamaImportManager(output_root, tmp_path / "data")
    start = dict(model_name="m:latest", base_url="http://ollama:11434", modelfile="FROM .")

    # "auto" sends this architecture through llama.cpp.
    with pytest.raises(ValueError, match="nvfp4 只適用 Safetensors"):
        manager.start("gemma", quantize="nvfp4", **start)
    with pytest.raises(ValueError, match="int8 只適用 Safetensors"):
        manager.start("llama", quantize="int8", import_format="gguf", **start)
    # A repo forced onto the GGUF path is known before its download.
    with pytest.raises(ValueError, match="mxfp4 只適用 Safetensors"):
        manager.start_from_hf("org/repo", "main", quantize="mxfp4", import_format="gguf", **start)
    assert manager.current is None
    assert not (tmp_path / "data" / "ollama_imports").exists() or not any(
        (tmp_path / "data" / "ollama_imports").iterdir()
    )


def _safetensors_import(tmp_path: Path, monkeypatch, version: str, quantize: str | None):
    """Run a Safetensors import of a small output against a fake Ollama."""
    output_root = tmp_path / "outputs"
    _vision_output(output_root, "glimmer", "MuseGlimmerForConditionalGeneration")
    calls = {"uploaded": [], "checked": 0}

    class FakeClient:
        def __init__(self, base_url):
            pass

        def version(self):
            return {"version": version}

        def blob_exists(self, _digest):
            calls["checked"] += 1
            return False

        def upload_blob(self, path, digest, progress):
            calls["uploaded"].append(path.name)
            progress(path.stat().st_size, path.stat().st_size)

        def create(self, model_name, files, quantize, options):
            calls.update(model_name=model_name, files=files, quantize=quantize)
            return {"status": "success"}

    monkeypatch.setattr("app.ollama_import.OllamaClient", FakeClient)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = OllamaImport(
        id="quantize-test",
        status="queued",
        output_name="glimmer",
        model_name="glimmer-heretic",
        base_url="http://ollama:11434",
        quantize=quantize,
        created_at="2026-01-01T00:00:00+00:00",
        modelfile="FROM .",
        resolved_format="safetensors",
    )
    manager.current = item
    manager._persist(item)
    manager._run(item.id)
    return item, calls


@pytest.mark.parametrize("quantize", ["int4", "nvfp4", "mxfp4", "int8", "mxfp8"])
def test_safetensors_import_hands_ollama_its_own_quantization_type(
    tmp_path: Path, monkeypatch, quantize: str
):
    item, calls = _safetensors_import(tmp_path, monkeypatch, "0.40.21", quantize)

    assert item.status == "completed", item.error
    assert sorted(calls["uploaded"]) == ["config.json", "model.safetensors"]
    assert calls["quantize"] == quantize


def test_safetensors_import_refuses_a_gguf_quantization_type_before_uploading(
    tmp_path: Path, monkeypatch
):
    # Ollama 0.40.21 answered /api/create with HTTP 400 "unsupported quantize
    # type" only after 55 GB had been uploaded.
    item, calls = _safetensors_import(tmp_path, monkeypatch, "0.40.21", "q4_K_M")

    assert item.status == "failed"
    assert "q4_K_M" in item.error and "nvfp4" in item.error
    assert calls["checked"] == 0 and calls["uploaded"] == []
    assert "model_name" not in calls


def test_safetensors_import_leaves_a_gguf_quantization_type_to_an_older_ollama(
    tmp_path: Path, monkeypatch
):
    item, calls = _safetensors_import(tmp_path, monkeypatch, "0.33.2", "q4_K_M")

    assert item.status == "completed", item.error
    assert calls["quantize"] == "q4_K_M"


def test_a_downloaded_repo_resolved_to_gguf_refuses_a_safetensors_quantization_type(
    tmp_path: Path, monkeypatch
):
    # "auto" on a repo is only resolved once its config.json is on disk.
    output_root = tmp_path / "outputs"
    _vision_output(output_root, "org--repo", "Gemma4UnifiedForConditionalGeneration")
    monkeypatch.setattr(
        "app.ollama_import.OllamaClient",
        lambda base_url: pytest.fail("nothing may reach Ollama"),
    )
    manager = OllamaImportManager(output_root, tmp_path / "data")
    monkeypatch.setattr(manager, "_ensure_download", lambda *args: None)
    item = OllamaImport(
        id="repo-quantize",
        status="queued",
        output_name="org--repo",
        model_name="repo",
        base_url="http://ollama:11434",
        quantize="nvfp4",
        created_at="2026-01-01T00:00:00+00:00",
        modelfile="FROM .",
        repo_id="org/repo",
        revision="main",
    )
    manager.current = item
    manager._persist(item)

    manager._run(item.id)

    assert item.status == "failed"
    assert item.resolved_format == "gguf"
    assert "nvfp4 只適用 Safetensors" in item.error


def test_gguf_import_attaches_a_converted_projector(tmp_path: Path, monkeypatch):
    output_root = tmp_path / "outputs"
    _vision_output(output_root, "vl", "Qwen3_5ForConditionalGeneration")
    gguf = output_root / ".gguf" / "vl" / "vl-Q4_K_M.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"quantized-gguf")
    tools = tmp_path / "llama.cpp"
    tools.mkdir()
    # The fake converter records every invocation so reuse can be asserted.
    (tools / "convert_hf_to_gguf.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "assert '--mmproj' in sys.argv and sys.argv[sys.argv.index('--outtype') + 1] == 'f16'\n"
        "Path(sys.argv[sys.argv.index('--outfile') + 1]).write_bytes(b'mmproj-gguf')\n"
        f"Path({str(tmp_path / 'calls')!r}).open('a').write('x')\n"
    )
    monkeypatch.setattr("app.ollama_import.LLAMA_CPP_DIR", tools)
    monkeypatch.setattr("app.ollama_import.PROJECTOR_DISK_RESERVE", 0)
    calls = {}

    class FakeClient:
        def __init__(self, base_url):
            pass

        def version(self):
            return {"version": "0.32.13"}

        def blob_exists(self, _digest):
            return True

        def create(self, model_name, files, quantize, options):
            calls.update(files=files, quantize=quantize)
            return {"status": "success"}

    monkeypatch.setattr("app.ollama_import.OllamaClient", FakeClient)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = OllamaImport(
        id="proj-test", status="queued", output_name="vl", model_name="vl:q4_k_m",
        base_url="http://ollama:11434", quantize="q4_K_M",
        created_at="2026-01-01T00:00:00+00:00", modelfile="FROM .",
        resolved_format="gguf", attach_projector=True,
    )
    manager.current = item
    manager._persist(item)

    manager._run(item.id)

    projector = projector_artifact_path(output_root, "vl")
    assert item.status == "completed", item.error
    assert projector.read_bytes() == b"mmproj-gguf"
    assert list(calls["files"]) == ["vl-Q4_K_M.gguf", projector.name]
    assert calls["quantize"] is None
    # Both blobs count toward the progress total.
    assert item.bytes_total == len(b"quantized-gguf") + len(b"mmproj-gguf")
    assert (tmp_path / "calls").read_text() == "x"

    # A second quantization level reuses the projector instead of reconverting.
    assert manager._ensure_projector(item, output_root / "vl") == projector
    assert (tmp_path / "calls").read_text() == "x"


def _glimmer_output(output_root: Path, name: str, vision: dict) -> Path:
    source = output_root / name
    source.mkdir(parents=True)
    (source / "config.json").write_text(
        json.dumps({"architectures": ["MuseGlimmerForConditionalGeneration"], "vision_config": vision})
    )
    (source / "model.safetensors").write_bytes(b"safetensors")
    return source


def test_glimmer_1_5_projector_needs_an_ollama_that_reads_its_type(tmp_path: Path):
    # llama.cpp's converter tells 1.5 from 1.0 by use_ij_pos_encoding.
    glimmer_1_5 = _glimmer_output(tmp_path, "glimmer-1.5", {"depth": 27, "use_ij_pos_encoding": True})
    glimmer_1_0 = _glimmer_output(tmp_path, "glimmer", {"depth": 27})
    other = _vision_output(tmp_path, "vl", "Qwen3_5ForConditionalGeneration")

    error = ollama_projector_version_error("0.40.21", glimmer_1_5)
    assert "0.40.25" in error and "projector" in error
    assert ollama_projector_version_error("0.40.24", glimmer_1_5) is not None
    assert ollama_projector_version_error("0.40.25", glimmer_1_5) is None
    assert ollama_projector_version_error("0.41.0-rc1", glimmer_1_5) is None
    assert ollama_projector_version_error("0.40.21", glimmer_1_0) is None
    assert ollama_projector_version_error("0.40.21", other) is None
    # Neither an unreadable version nor an unreadable config blocks the import.
    assert ollama_projector_version_error("未知", glimmer_1_5) is None
    assert ollama_projector_version_error("0.40.21", tmp_path / "missing") is None


def test_glimmer_1_5_projector_import_stops_before_converting_for_an_older_ollama(
    tmp_path: Path, monkeypatch
):
    output_root = tmp_path / "outputs"
    _glimmer_output(output_root, "glimmer", {"depth": 27, "use_ij_pos_encoding": True})

    class FakeClient:
        def __init__(self, base_url):
            pass

        def version(self):
            return {"version": "0.40.21"}

    monkeypatch.setattr("app.ollama_import.OllamaClient", FakeClient)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    monkeypatch.setattr(manager, "_ensure_gguf", lambda *args: pytest.fail("nothing may be converted"))
    item = OllamaImport(
        id="glimmer-old-ollama", status="queued", output_name="glimmer", model_name="glimmer:q4_k_m",
        base_url="http://ollama:11434", quantize="q4_K_M",
        created_at="2026-01-01T00:00:00+00:00", modelfile="FROM .",
        resolved_format="gguf", attach_projector=True,
    )
    manager.current = item
    manager._persist(item)

    manager._run(item.id)

    assert item.status == "failed"
    assert "0.40.25" in item.error and "projector" in item.error


def test_llama_cpp_revision_is_read_from_the_image(tmp_path: Path):
    assert llama_cpp_revision(tmp_path) is None
    (tmp_path / "REVISION").write_text("\n")
    assert llama_cpp_revision(tmp_path) is None
    (tmp_path / "REVISION").write_text("22089e2be17c78565b3a63f3d3a2285ff008f83e\n")
    assert llama_cpp_revision(tmp_path) == "22089e2be17c78565b3a63f3d3a2285ff008f83e"


def test_a_projector_is_only_reused_when_this_llama_cpp_converted_it(tmp_path: Path):
    projector = tmp_path / "vl-mmproj-F16.gguf"
    projector.write_bytes(b"mmproj")
    record = projector_record_path(projector)
    assert record.parent == projector.parent and "vl" not in record.name

    # Nothing recorded about this image's llama.cpp: nothing to compare with.
    assert projector_reuse_blocker(projector, None) is None
    # A projector from before the records, and one from another llama.cpp.
    assert "沒有紀錄" in projector_reuse_blocker(projector, "b" * 40)
    record.write_text(json.dumps({"file": projector.name, "llama_cpp_revision": "a" * 40}))
    blocker = projector_reuse_blocker(projector, "b" * 40)
    assert "a" * 12 in blocker and "b" * 12 in blocker
    assert projector_reuse_blocker(projector, "a" * 40) is None
    # The folder's one record may be about a projector of the other float type.
    other = json.dumps({"file": "vl-mmproj-F32.gguf", "llama_cpp_revision": "a" * 40})
    for broken in ("", "not json", "[]", json.dumps({"llama_cpp_revision": "a" * 40}), other,
                   json.dumps({"file": projector.name, "llama_cpp_revision": None})):
        record.write_text(broken)
        assert projector_reuse_blocker(projector, "a" * 40) is not None


def test_a_projector_from_another_llama_cpp_is_converted_again(tmp_path: Path, monkeypatch):
    # Muse Glimmer 1.5: the projector an older llama.cpp wrote has 1.0's type,
    # and Ollama answers every image with one repeated token when it gets it.
    output_root = tmp_path / "outputs"
    source = _vision_output(output_root, "vl", "Qwen3_5ForConditionalGeneration")
    projector = projector_artifact_path(output_root, "vl")
    projector.parent.mkdir(parents=True)
    projector.write_bytes(b"old-mmproj")
    tools = tmp_path / "llama.cpp"
    tools.mkdir()
    (tools / "convert_hf_to_gguf.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "Path(sys.argv[sys.argv.index('--outfile') + 1]).write_bytes(b'new-mmproj')\n"
        f"Path({str(tmp_path / 'calls')!r}).open('a').write('x')\n"
    )
    (tools / "REVISION").write_text("b" * 40 + "\n")
    monkeypatch.setattr("app.ollama_import.LLAMA_CPP_DIR", tools)
    monkeypatch.setattr("app.ollama_import.PROJECTOR_DISK_RESERVE", 0)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = OllamaImport(
        id="proj-stale", status="running", output_name="vl", model_name="vl:q4_k_m",
        base_url="http://ollama:11434", quantize="q4_K_M",
        created_at="2026-01-01T00:00:00+00:00", modelfile="FROM .",
        resolved_format="gguf", attach_projector=True,
    )
    manager.current = item
    manager._persist(item)
    log = tmp_path / "data" / "ollama_imports" / item.id / "run.log"

    # No record: converted before this image kept them.
    assert manager._ensure_projector(item, source) == projector
    assert projector.read_bytes() == b"new-mmproj"
    assert json.loads(projector_record_path(projector).read_text()) == {
        "file": "vl-mmproj-F16.gguf", "llama_cpp_revision": "b" * 40,
    }
    assert (tmp_path / "calls").read_text() == "x"
    assert "沒有紀錄" in log.read_text(encoding="utf-8")

    # Same llama.cpp: reused.
    assert manager._ensure_projector(item, source) == projector
    assert (tmp_path / "calls").read_text() == "x"

    # The image moves to another llama.cpp: converted again, and recorded.
    (tools / "REVISION").write_text("c" * 40 + "\n")
    projector.write_bytes(b"old-mmproj")
    assert manager._ensure_projector(item, source) == projector
    assert projector.read_bytes() == b"new-mmproj"
    assert json.loads(projector_record_path(projector).read_text())["llama_cpp_revision"] == "c" * 40
    assert (tmp_path / "calls").read_text() == "xx"
    assert "由另一版 llama.cpp 轉出" in log.read_text(encoding="utf-8")


def test_only_glimmer_1_5_gets_an_f32_projector(tmp_path: Path):
    glimmer_1_5 = _glimmer_output(tmp_path, "glimmer-1.5", {"depth": 27, "use_ij_pos_encoding": True})
    glimmer_1_0 = _glimmer_output(tmp_path, "glimmer", {"depth": 27})
    other = _vision_output(tmp_path, "vl", "Qwen3_5ForConditionalGeneration")

    assert projector_outtype(glimmer_1_5) == "f32"
    assert projector_outtype(glimmer_1_0) == "f16"
    assert projector_outtype(other) == "f16"
    assert projector_outtype(tmp_path / "missing") == "f16"
    assert projector_artifact_path(tmp_path, "m").name == "m-mmproj-F16.gguf"
    assert projector_artifact_path(tmp_path, "m", "f32").name == "m-mmproj-F32.gguf"


def test_glimmer_1_5_projector_is_converted_in_f32_and_replaces_the_f16_one(tmp_path: Path, monkeypatch):
    # Ollama 0.40.25 answered every image with one repeated token when given
    # the f16 projector, and read the images correctly with the f32 one.
    output_root = tmp_path / "outputs"
    source = _glimmer_output(output_root, "glimmer", {"depth": 27, "use_ij_pos_encoding": True})
    stale = projector_artifact_path(output_root, "glimmer")
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"f16-mmproj")
    text_gguf = stale.with_name("glimmer-Q4_K_M.gguf")
    text_gguf.write_bytes(b"text")
    tools = tmp_path / "llama.cpp"
    tools.mkdir()
    (tools / "convert_hf_to_gguf.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "outtype = sys.argv[sys.argv.index('--outtype') + 1]\n"
        "Path(sys.argv[sys.argv.index('--outfile') + 1]).write_bytes(('mmproj-' + outtype).encode())\n"
        f"Path({str(tmp_path / 'calls')!r}).open('a').write('x')\n"
    )
    (tools / "REVISION").write_text("b" * 40 + "\n")
    monkeypatch.setattr("app.ollama_import.LLAMA_CPP_DIR", tools)
    monkeypatch.setattr("app.ollama_import.PROJECTOR_DISK_RESERVE", 0)
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = OllamaImport(
        id="glimmer-f32", status="running", output_name="glimmer", model_name="glimmer:q4_k_m",
        base_url="http://ollama:11434", quantize="q4_K_M",
        created_at="2026-01-01T00:00:00+00:00", modelfile="FROM .",
        resolved_format="gguf", attach_projector=True,
    )
    manager.current = item
    manager._persist(item)

    projector = manager._ensure_projector(item, source)

    assert projector == projector_artifact_path(output_root, "glimmer", "f32")
    assert projector.read_bytes() == b"mmproj-f32"
    assert json.loads(projector_record_path(projector).read_text()) == {
        "file": "glimmer-mmproj-F32.gguf", "llama_cpp_revision": "b" * 40,
    }
    # The superseded projector is gone; the text model next to it is not touched.
    assert not stale.exists() and text_gguf.read_bytes() == b"text"
    log = (tmp_path / "data" / "ollama_imports" / item.id / "run.log").read_text(encoding="utf-8")
    assert "F32" in log and "已移除先前的 F16 projector" in log
    # And it is reused as any other projector is.
    assert manager._ensure_projector(item, source) == projector
    assert (tmp_path / "calls").read_text() == "x"


def test_an_f32_projector_needs_more_free_disk(tmp_path: Path, monkeypatch):
    output_root = tmp_path / "outputs"
    source = _glimmer_output(output_root, "glimmer", {"depth": 27, "use_ij_pos_encoding": True})
    tools = tmp_path / "llama.cpp"
    tools.mkdir()
    (tools / "convert_hf_to_gguf.py").write_text("raise SystemExit('must not run')\n")
    monkeypatch.setattr("app.ollama_import.LLAMA_CPP_DIR", tools)
    free = 10 * 1024**3
    monkeypatch.setattr("app.ollama_import.shutil.disk_usage", lambda _path: SimpleNamespace(free=free))
    manager = OllamaImportManager(output_root, tmp_path / "data")
    item = OllamaImport(
        id="glimmer-disk", status="running", output_name="glimmer", model_name="glimmer:q4_k_m",
        base_url="http://ollama:11434", quantize="q4_K_M",
        created_at="2026-01-01T00:00:00+00:00", modelfile="FROM .",
        resolved_format="gguf", attach_projector=True,
    )
    manager.current = item
    manager._persist(item)

    # 10 GiB is plenty for an f16 projector (3 GiB), not for this one (12 GiB).
    with pytest.raises(RuntimeError, match="12.0 GiB"):
        manager._ensure_projector(item, source)


def test_the_image_records_the_llama_cpp_it_builds():
    root = Path(__file__).resolve().parent.parent
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    pinned = re.search(r"^ARG LLAMA_CPP_REF=([0-9a-f]{40})$", dockerfile, re.MULTILINE).group(1)
    # Written before .git is removed, so a branch or tag given as a build argument is recorded as its commit.
    assert dockerfile.index("git rev-parse HEAD > REVISION") < dockerfile.index("rm -rf .git build")
    for readme in ("README.md", "README.zh-TW.md"):
        assert pinned in (root / readme).read_text(encoding="utf-8"), readme


def test_outputs_listing_flags_vision_models(tmp_path: Path):
    output_root = tmp_path / "outputs"
    _vision_output(output_root, "vl", "Qwen3_5ForConditionalGeneration")
    manager = OllamaImportManager(output_root, tmp_path / "data")
    [output] = manager.list_outputs()
    assert output["has_vision"] is True
    assert OllamaImportRequest(
        output_name="vl", model_name="vl:latest", base_url="http://ollama:11434",
        attach_projector=True,
    ).attach_projector is True


def test_delete_output_removes_safetensors_and_matching_gguf(tmp_path: Path):
    output_root = tmp_path / "outputs"
    source = output_root / "gemma"
    source.mkdir(parents=True)
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"source")
    gguf = output_root / ".gguf" / "gemma"
    gguf.mkdir(parents=True)
    (gguf / "gemma-Q4_K_M.gguf").write_bytes(b"gguf")
    manager = OllamaImportManager(output_root, tmp_path / "data")

    result = manager.delete_output("gemma")

    assert result == {"output_name": "gemma", "deleted_bytes": 12}
    assert not source.exists()
    assert not gguf.exists()


def test_delete_output_blocks_active_import_and_path_traversal(tmp_path: Path):
    output_root = tmp_path / "outputs"
    source = output_root / "gemma"
    source.mkdir(parents=True)
    (source / "model.safetensors").write_bytes(b"source")
    manager = OllamaImportManager(output_root, tmp_path / "data")
    manager.current = OllamaImport(
        id="active",
        status="running",
        output_name="gemma",
        model_name="gemma",
        base_url="http://ollama:11434",
        quantize=None,
        created_at="2026-01-01T00:00:00+00:00",
    )

    with pytest.raises(RuntimeError, match="正在匯入"):
        manager.delete_output("gemma")
    with pytest.raises(ValueError, match="無效"):
        manager.delete_output("../gemma")
    assert source.exists()


def test_adapter_ollama_support_and_merge_base_suggestion():
    assert adapter_supported_by_ollama(["LlamaForCausalLM"])
    assert adapter_supported_by_ollama(["Gemma2ForCausalLM"])
    assert not adapter_supported_by_ollama(["Qwen3_5ForConditionalGeneration"])
    assert not adapter_supported_by_ollama([])

    outputs = ["ThinkingCap-Qwen3.6-27B-heretic-6f87a8", "gemma-4-12B-it-heretic-b9a462"]
    assert (
        suggest_merge_base("bottlecapai/ThinkingCap-Qwen3.6-27B", outputs)
        == "ThinkingCap-Qwen3.6-27B-heretic-6f87a8"
    )
    assert suggest_merge_base("google/gemma-4-12B-it", outputs) == "gemma-4-12B-it-heretic-b9a462"
    assert suggest_merge_base("org/unrelated-model", outputs) is None
    assert suggest_merge_base(None, outputs) is None


def test_merge_auxiliary_files_exclude_weights_hidden_and_existing(tmp_path: Path):
    base = tmp_path / "base"
    output = tmp_path / "output"
    base.mkdir()
    output.mkdir()
    (base / "model-00001-of-00002.safetensors").write_bytes(b"w")
    (base / "model.safetensors.index.json").write_text("{}")
    (base / "tokenizer.json").write_text("{}")
    (base / "config.json").write_text("{}")
    (base / ".hidden").write_text("x")
    (output / "config.json").write_text("{}")

    assert [path.name for path in auxiliary_files(base, output)] == ["tokenizer.json"]

    # Subfolders come along with their place in the tree, except weights in
    # other formats and anything hidden.
    (base / "tokenizer-compat").mkdir()
    (base / "tokenizer-compat" / "merges.txt").write_text("a b")
    (base / "onnx").mkdir()
    (base / "onnx" / "model.onnx").write_bytes(b"w")
    (base / "onnx" / "extra.safetensors").write_bytes(b"w")
    (base / ".cache").mkdir()
    (base / ".cache" / "state.json").write_text("{}")
    assert auxiliary_files(base, output) == [
        Path("tokenizer-compat/merges.txt"), Path("tokenizer.json"),
    ]
    lora_merge.copy_auxiliary_files(base, output)
    assert (output / "tokenizer-compat" / "merges.txt").read_text() == "a b"
    assert (output / "tokenizer.json").is_file() and not (output / "onnx").exists()
    # What is already there is left alone.
    assert auxiliary_files(base, output) == []
    assert model_class_name(base) is None
    (base / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5ForConditionalGeneration"]}))
    assert model_class_name(base) == "Qwen3_5ForConditionalGeneration"


def test_lora_merge_rejects_invalid_inputs(tmp_path: Path):
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    manager = LoRAManager(data)
    gguf_only = data / "loras" / "ggufonly"
    gguf_only.mkdir(parents=True)
    (gguf_only / "adapter.gguf").write_bytes(b"g")
    adapter = data / "loras" / "mylora"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    base = outputs / "base-model"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    (outputs / "already").mkdir()

    with pytest.raises(ValueError, match="Safetensors"):
        manager.start_merge("ggufonly", "base-model", "merged", outputs)
    with pytest.raises(ValueError, match="基底"):
        manager.start_merge("mylora", "missing-base", "merged", outputs)
    with pytest.raises(ValueError, match="已存在"):
        manager.start_merge("mylora", "base-model", "already", outputs)
    with pytest.raises(ValueError, match="找不到 LoRA"):
        manager.start_merge("missing", "base-model", "merged", outputs)
    with pytest.raises(ValueError, match="Ollama"):
        manager.start_merge("mylora", "qwen3.6:27b", "merged", outputs)
    with pytest.raises(ValueError, match="organization/repository"):
        manager.start_merge("mylora", "a/b/c", "merged", outputs)
    models = tmp_path / "models"
    local_model = models / "my-base"
    local_model.mkdir(parents=True)
    with pytest.raises(ValueError, match="路徑形式"):
        manager.start_merge("mylora", str(outputs / "base-model"), "merged", outputs, models)
    with pytest.raises(ValueError, match="不支援路徑"):
        manager.start_merge("mylora", str(local_model), "merged", outputs, None)
    with pytest.raises(ValueError, match="完整的基底模型"):
        manager.start_merge("mylora", str(local_model), "merged", outputs, models)


def test_lora_merge_publishes_output_atomically(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    manager = LoRAManager(data)
    adapter = data / "loras" / "mylora"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base"}))
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    base = outputs / "base-model"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    (base / "config.json").write_text("{}")

    class FakeProcess:
        def __init__(self, command, **_kwargs):
            staging = Path(command[command.index("--output") + 1])
            staging.mkdir(parents=True)
            (staging / "model.safetensors").write_bytes(b"merged")
            (staging / "config.json").write_text("{}")
            self.stdout = iter(["合併完成\n"])
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr("app.lora_manager.subprocess.Popen", FakeProcess)
    task = manager.start_merge("mylora", "base-model", "merged-out", outputs)
    assert task.operation == "merge"
    for _ in range(100):
        if manager.current.status in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert manager.current.status == "completed", manager.current.error
    assert (outputs / "merged-out" / "model.safetensors").read_bytes() == b"merged"
    assert not (outputs / f".merge-{task.id}").exists()
    assert "合併完成" in (data / "lora_tasks" / task.id / "run.log").read_text(encoding="utf-8")


def _write_safetensors(path: Path, tensors: dict[str, list[int]], metadata: dict | None = None) -> None:
    """A valid Safetensors file with zeroed float32 tensors of the given shapes."""
    header: dict = {}
    offset = 0
    for name, shape in tensors.items():
        size = 4 * math.prod(shape)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    if metadata is not None:
        header["__metadata__"] = metadata
    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(len(blob).to_bytes(8, "little") + blob + bytes(offset))


def test_patch_merge_plans_only_named_linear_updates(tmp_path: Path):
    base = tmp_path / "base"
    base.mkdir()
    _write_safetensors(
        base / "model-00001-of-00002.safetensors",
        {"model.layers.0.attn.o_proj.weight": [8, 6], "model.embed.weight": [10, 6]},
        metadata={"format": "pt"},
    )
    _write_safetensors(
        base / "model-00002-of-00002.safetensors",
        {"model.layers.1.mlp.down_proj.weight": [6, 4], "model.layers.1.mlp.experts.down_proj": [2, 6, 4]},
    )
    header = lora_merge.read_safetensors_header(base / "model-00001-of-00002.safetensors")
    assert set(header) == {"model.layers.0.attn.o_proj.weight", "model.embed.weight"}

    # Without an index the weight files themselves say what they hold.
    files = lora_merge.base_tensor_files(base)
    assert files["model.layers.1.mlp.down_proj.weight"].name == "model-00002-of-00002.safetensors"
    # With one, it is authoritative (and saves reading every header).
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: path.name for name, path in files.items()}})
    )
    assert lora_merge.base_tensor_files(base) == files

    prefix = "base_model.model."
    adapter = {
        f"{prefix}model.layers.0.attn.o_proj.lora_A.weight": [3, 6],
        f"{prefix}model.layers.0.attn.o_proj.lora_B.weight": [8, 3],
        f"{prefix}model.layers.1.mlp.down_proj.lora_A.weight": [3, 4],
        f"{prefix}model.layers.1.mlp.down_proj.lora_B.weight": [6, 3],
    }
    plan = lora_merge.plan_patches(adapter, files)
    assert {path.name: sorted(targets) for path, targets in plan.items()} == {
        "model-00001-of-00002.safetensors": ["model.layers.0.attn.o_proj.weight"],
        "model-00002-of-00002.safetensors": ["model.layers.1.mlp.down_proj.weight"],
    }
    a_key, b_key = plan[base / "model-00001-of-00002.safetensors"]["model.layers.0.attn.o_proj.weight"]
    assert a_key.endswith("lora_A.weight") and b_key.endswith("lora_B.weight")

    def planning_fails(changes: dict, match: str) -> None:
        shapes = {**adapter, **changes}
        shapes = {key: value for key, value in shapes.items() if value is not None}
        with pytest.raises(lora_merge.PatchUnsupported, match=match):
            lora_merge.plan_patches(shapes, files)

    # Anything that is not W + B @ A on a stored tensor needs the loaded model.
    planning_fails({f"{prefix}model.embed.lora_embedding_A": [3, 10]}, "以外的權重")
    planning_fails({f"{prefix}model.layers.0.attn.o_proj.lora_B.weight": None}, "缺少")
    planning_fails(
        {f"{prefix}model.missing.lora_A.weight": [3, 6], f"{prefix}model.missing.lora_B.weight": [8, 3]},
        "找不到 model.missing.weight",
    )
    planning_fails({f"{prefix}model.layers.0.attn.o_proj.lora_B.weight": [8, 2]}, "rank")
    # A transposed or differently sized weight would be silently corrupted.
    planning_fails(
        {
            f"{prefix}model.layers.0.attn.o_proj.lora_A.weight": [3, 8],
            f"{prefix}model.layers.0.attn.o_proj.lora_B.weight": [6, 3],
        },
        "形狀",
    )


def test_patch_merge_plans_expert_ablations_for_both_ways_experts_are_stored(tmp_path: Path):
    base = tmp_path / "base"
    base.mkdir()
    fused = "model.layers.0.mlp.experts.down_proj"
    separate = "model.layers.1.mlp.experts.down_proj"
    _write_safetensors(
        base / "model-00001-of-00002.safetensors",
        # The way the model holds them, and the way Qwen's checkpoints store them.
        {fused: [3, 6, 4], "model.layers.0.mlp.experts.gate_up_proj": [3, 8, 6]},
    )
    _write_safetensors(
        base / "model-00002-of-00002.safetensors",
        # The way Transformers saves them: one matrix per expert.
        {
            **{f"model.layers.1.mlp.experts.{n}.down_proj.weight": [6, 4] for n in (0, 1, 10)},
            "model.layers.1.mlp.experts.0.gate_proj.weight": [4, 6],
            "model.layers.1.mlp.shared_expert.down_proj.weight": [6, 4],
        },
    )
    files = lora_merge.base_tensor_files(base)
    ablations = {
        f"{fused}.direction": [6], f"{fused}.weight": [],
        f"{separate}.direction": [6], f"{separate}.weight": [],
    }
    plan = lora_merge.plan_expert_ablations(ablations, files)
    assert {path.name: targets for path, targets in plan.items()} == {
        "model-00001-of-00002.safetensors": {fused: fused},
        "model-00002-of-00002.safetensors": {
            f"model.layers.1.mlp.experts.{n}.down_proj.weight": separate for n in (0, 1, 10)
        },
    }
    # No ablation file, nothing to do.
    assert lora_merge.plan_expert_ablations({}, files) == {}

    def planning_fails(changes: dict, match: str) -> None:
        shapes = {**ablations, **changes}
        shapes = {key: value for key, value in shapes.items() if value is not None}
        with pytest.raises(lora_merge.PatchUnsupported, match=match):
            lora_merge.plan_expert_ablations(shapes, files)

    planning_fails({"something.else": [6]}, "無法辨識")
    planning_fails({f"{fused}.weight": None}, "缺少")
    planning_fails({f"{fused}.weight": [1]}, "形狀不正確")
    planning_fails({f"{fused}.direction": [1, 2, 6]}, "形狀不正確")
    missing = "model.layers.9.mlp.experts.down_proj"
    planning_fails({f"{missing}.direction": [6], f"{missing}.weight": []}, f"找不到 {missing}")
    # The direction lives in the output space of the projection.
    planning_fails({f"{fused}.direction": [4]}, "不符")
    planning_fails({f"{separate}.direction": [4]}, "不符")
    planning_fails({f"{fused}.direction": [6, 2]}, "不符")

    # Several directions ablated together come as one row each.
    together = {**ablations, f"{fused}.direction": [2, 6], f"{separate}.direction": [2, 6]}
    assert lora_merge.plan_expert_ablations(together, files) == plan

    # Whitened directions bring a reader for each direction, which changes how
    # the edit is computed but not which tensors it is for.
    whitened = {**together, f"{fused}.reader": [2, 6], f"{separate}.reader": [2, 6]}
    assert lora_merge.plan_expert_ablations(whitened, files) == plan
    planning_fails({f"{fused}.reader": [2, 6]}, "reader")
    # A reader alone is not an ablation.
    planning_fails({f"{fused}.direction": None, f"{fused}.reader": [6]}, "缺少")


def test_merge_strength_override_scales_the_expert_ablation_too(tmp_path: Path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 3, "lora_alpha": 3}))
    assert lora_merge.strength_factor(tmp_path, None) == 1.0
    assert lora_merge.strength_factor(tmp_path, 1.5) == 0.5
    assert lora_merge.strength_factor(tmp_path, 6) == 2.0


def test_adapter_with_an_expert_ablation_is_only_usable_merged(tmp_path: Path, monkeypatch):
    manager = LoRAManager(tmp_path / "data")
    directory = manager.root / "qwen4"
    directory.mkdir(parents=True)
    (directory / "adapter_config.json").write_text(json.dumps({"r": 3, "lora_alpha": 3}))
    (directory / "adapter_model.safetensors").write_bytes(b"weights")
    assert inspect_adapter(directory)["expert_ablation"] is False

    (directory / lora_merge.EXPERT_ABLATION_FILE).write_bytes(b"ablation")
    details = inspect_adapter(directory)
    assert details["expert_ablation"] is True
    # Ollama's adapter importer gets the files it understands, which the
    # ablation is not among; importing the adapter alone would drop it.
    assert details["files"] == ["adapter_config.json", "adapter_model.safetensors"]
    with pytest.raises(ValueError, match="請先合併"):
        manager.start_import("qwen4", "qwen4-test", "qwen4:35b", "http://localhost:11434")
    # A download from the Hub brings the ablation along.
    assert lora_merge.EXPERT_ABLATION_FILE in LoRAManager.DOWNLOAD_PATTERNS

    # The listing says so even for an architecture Ollama takes adapters for.
    monkeypatch.setattr(
        app_main.lora_manager, "list",
        lambda: [
            {"name": "qwen4", "format": "safetensors", "base_model": "org/base", "expert_ablation": True},
            {"name": "plain", "format": "safetensors", "base_model": "org/base", "expert_ablation": False},
        ],
    )
    monkeypatch.setattr(
        app_main.ollama_manager, "list_outputs",
        lambda: [{"name": "base", "architectures": ["LlamaForCausalLM"]}],
    )
    monkeypatch.setattr(app_main, "suggest_merge_base", lambda base_model, outputs: "base")
    monkeypatch.setattr(app_main, "adapter_supported_by_ollama", lambda architectures: True)
    listed = {item["name"]: item["ollama_adapter_supported"] for item in app_main.list_loras()}
    assert listed == {"qwen4": False, "plain": True}


def test_patch_merge_refuses_adapter_features_it_cannot_apply():
    plain = SimpleNamespace(
        use_dora=False, fan_in_fan_out=False, lora_bias=False, modules_to_save=None,
        alpha_pattern={}, layer_replication=None, rank_pattern={"o_proj": 4},
    )
    # A rank_pattern is fine: the rank is read off each pair of factors.
    lora_merge.check_patchable(plain)
    for feature, value in (
        ("use_dora", True), ("fan_in_fan_out", True), ("lora_bias", True),
        ("modules_to_save", ["lm_head"]), ("alpha_pattern", {"o_proj": 8}),
    ):
        config = SimpleNamespace(**{**vars(plain), feature: value})
        with pytest.raises(lora_merge.PatchUnsupported):
            lora_merge.check_patchable(config)


def test_merge_patches_weight_files_only_when_the_model_cannot_be_loaded(tmp_path: Path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    _write_safetensors(base / "model.safetensors", {"w": [1000, 250]})
    weights = (base / "model.safetensors").stat().st_size

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    monkeypatch.setattr(lora_merge, "available_memory", lambda: weights * 10)
    assert lora_merge.choose_strategy(base, adapter) == "load"
    # Loading needs the weights in RAM with room to spare.
    monkeypatch.setattr(lora_merge, "available_memory", lambda: weights)
    assert lora_merge.choose_strategy(base, adapter) == "patch"
    # Not knowing keeps the long-standing behaviour.
    monkeypatch.setattr(lora_merge, "available_memory", lambda: None)
    assert lora_merge.choose_strategy(base, adapter) == "load"

    # An expert ablation next to the adapter is only ever written into the
    # weight files: loading and saving the model would not apply it.
    with_experts = tmp_path / "with-experts"
    with_experts.mkdir()
    (with_experts / lora_merge.EXPERT_ABLATION_FILE).write_bytes(b"")
    monkeypatch.setattr(lora_merge, "available_memory", lambda: weights * 10)
    assert lora_merge.choose_strategy(base, with_experts) == "patch"
    with pytest.raises(RuntimeError, match="--strategy patch"):
        lora_merge.load_merge(base, with_experts, tmp_path / "out")

    calls = []
    monkeypatch.setattr(lora_merge, "patch_merge", lambda *args: calls.append(("patch", args)))
    monkeypatch.setattr(lora_merge, "load_merge", lambda *args: calls.append(("load", args)))
    monkeypatch.setattr(lora_merge, "choose_strategy", lambda base, adapter: "patch")
    arguments = (base, adapter, tmp_path / "out", 1.5)
    lora_merge.merge(*arguments)
    lora_merge.merge(*arguments, strategy="load")
    lora_merge.merge(*arguments, strategy="patch")
    assert calls == [("patch", arguments), ("load", arguments), ("patch", arguments)]

    # The CLI leaves the choice to the merge unless told otherwise.
    seen = {}
    monkeypatch.setattr(
        lora_merge, "merge", lambda *args, **options: seen.update(args=args, options=options)
    )
    monkeypatch.setattr(sys, "argv", ["lora_merge", "--base", "/b", "--adapter", "/a", "--output", "/o"])
    assert lora_merge.main() == 0 and seen["options"] == {}
    monkeypatch.setattr(
        sys, "argv",
        ["lora_merge", "--base", "/b", "--adapter", "/a", "--output", "/o", "--strategy", "patch"],
    )
    assert lora_merge.main() == 0 and seen["options"] == {"strategy": "patch"}


def test_inspect_adapter_reports_rank_and_alpha(tmp_path: Path):
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base", "r": 3, "lora_alpha": 3})
    )
    (tmp_path / "adapter_model.safetensors").write_bytes(b"w")
    details = inspect_adapter(tmp_path)
    assert (details["r"], details["lora_alpha"]) == (3, 3)
    # An adapter that does not record them still lists (GGUF adapters, odd configs).
    (tmp_path / "adapter_config.json").write_text("{}")
    details = inspect_adapter(tmp_path)
    assert (details["r"], details["lora_alpha"]) == (None, None)


def test_lora_merge_passes_alpha_override_to_the_merge_process(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    manager = LoRAManager(data)
    adapter = data / "loras" / "mylora"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 3, "lora_alpha": 3}))
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    base = outputs / "base-model"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    (base / "config.json").write_text("{}")
    commands = []

    class FakeProcess:
        def __init__(self, command, **_kwargs):
            commands.append(command)
            staging = Path(command[command.index("--output") + 1])
            staging.mkdir(parents=True)
            (staging / "model.safetensors").write_bytes(b"merged")
            (staging / "config.json").write_text("{}")
            self.stdout = iter([])
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr("app.lora_manager.subprocess.Popen", FakeProcess)
    with pytest.raises(ValueError, match="lora_alpha"):
        manager.start_merge("mylora", "base-model", "half", outputs, lora_alpha=0)

    task = manager.start_merge("mylora", "base-model", "half", outputs, lora_alpha=1.5)
    for _ in range(100):
        if manager.current.status in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert manager.current.status == "completed", manager.current.error
    assert task.lora_alpha == 1.5
    assert commands[0][commands[0].index("--lora-alpha") + 1] == "1.5"
    assert "lora_alpha = 1.5" in (data / "lora_tasks" / task.id / "run.log").read_text(encoding="utf-8")

    # Without an override the adapter's own value is left to PEFT.
    task = manager.start_merge("mylora", "base-model", "full", outputs)
    for _ in range(100):
        if manager.current.status in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert "--lora-alpha" not in commands[1]


def test_lora_merge_cli_and_scaling(monkeypatch):
    calls = {}
    monkeypatch.setattr(lora_merge, "merge", lambda *args: calls.__setitem__("args", args))
    monkeypatch.setattr(
        sys, "argv", ["lora_merge", "--base", "/b", "--adapter", "/a", "--output", "/o", "--lora-alpha", "1.5"]
    )
    assert lora_merge.main() == 0
    assert calls["args"] == (Path("/b"), Path("/a"), Path("/o"), 1.5)
    monkeypatch.setattr(sys, "argv", ["lora_merge", "--base", "/b", "--adapter", "/a", "--output", "/o"])
    assert lora_merge.main() == 0
    assert calls["args"][3] is None
    monkeypatch.setattr(
        sys, "argv", ["lora_merge", "--base", "/b", "--adapter", "/a", "--output", "/o", "--lora-alpha", "0"]
    )
    with pytest.raises(SystemExit):
        lora_merge.main()
    # Mirrors PEFT: alpha / r, or alpha / sqrt(r) with rsLoRA.
    assert lora_merge.lora_scaling(3, 3) == 1.0
    assert lora_merge.lora_scaling(3, 1.5) == 0.5
    assert lora_merge.lora_scaling(4, 2, use_rslora=True) == 1.0
    assert LoRAMergeRequest(lora_name="x", base_output="b", output_name="o", lora_alpha=1.5).lora_alpha == 1.5
    with pytest.raises(ValidationError):
        LoRAMergeRequest(lora_name="x", base_output="b", output_name="o", lora_alpha=0)


def test_lora_merge_downloads_hf_base(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    manager = LoRAManager(data)
    adapter = data / "loras" / "mylora"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    snapshot = tmp_path / "hf-cache" / "snap"

    def fake_snapshot_download(repo_id, token=None, ignore_patterns=None):
        assert repo_id == "Qwen/Qwen3.6-27B"
        assert token == "hf_secret"
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / "model.safetensors").write_bytes(b"weights")
        (snapshot / "config.json").write_text("{}")
        return str(snapshot)

    class FakeProcess:
        def __init__(self, command, **_kwargs):
            assert command[command.index("--base") + 1] == str(snapshot)
            staging = Path(command[command.index("--output") + 1])
            staging.mkdir(parents=True)
            (staging / "model.safetensors").write_bytes(b"merged")
            self.stdout = iter([])
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr("app.lora_manager.snapshot_download", fake_snapshot_download)
    monkeypatch.setattr("app.lora_manager.subprocess.Popen", FakeProcess)
    task = manager.start_merge(
        "mylora", "Qwen/Qwen3.6-27B", "merged-out", outputs, None, "hf_secret"
    )
    for _ in range(100):
        if manager.current.status in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert manager.current.status == "completed", manager.current.error
    assert (outputs / "merged-out" / "model.safetensors").read_bytes() == b"merged"
    log = (data / "lora_tasks" / task.id / "run.log").read_text(encoding="utf-8")
    assert "下載基底模型" in log


def test_lora_merge_accepts_models_dir_path_as_base(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    models = tmp_path / "models"
    outputs.mkdir()
    manager = LoRAManager(data)
    adapter = data / "loras" / "mylora"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    base = models / "my-base"
    base.mkdir(parents=True)
    (base / "model.safetensors").write_bytes(b"weights")

    class FakeProcess:
        def __init__(self, command, **_kwargs):
            assert command[command.index("--base") + 1] == str(base.resolve())
            staging = Path(command[command.index("--output") + 1])
            staging.mkdir(parents=True)
            (staging / "model.safetensors").write_bytes(b"merged")
            self.stdout = iter([])
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr("app.lora_manager.subprocess.Popen", FakeProcess)
    manager.start_merge("mylora", str(base), "merged-out", outputs, models)
    for _ in range(100):
        if manager.current.status in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert manager.current.status == "completed", manager.current.error
    assert (outputs / "merged-out" / "model.safetensors").read_bytes() == b"merged"


def test_parse_task_list_validates_and_dedupes():
    assert parse_task_list("hellaswag, arc_challenge hellaswag") == ["hellaswag", "arc_challenge"]
    with pytest.raises(ValueError, match="無效的評測任務名稱"):
        parse_task_list("hellaswag;rm")
    with pytest.raises(ValueError, match="無效的評測任務名稱"):
        parse_task_list("-flag")
    with pytest.raises(ValueError, match="至少"):
        parse_task_list("  ,  ")


def test_summarize_results_keeps_primary_metrics():
    raw = {
        "results": {
            "gsm8k": {
                "alias": "gsm8k",
                "sample_len,none": 30,
                "exact_match,strict-match": 0.55123,
                "exact_match_stderr,strict-match": 0.013,
                "exact_match,flexible-extract": 0.6,
                "exact_match_stderr,flexible-extract": 0.012,
            },
            "hellaswag": {"acc,none": 0.5, "acc_norm,none": 0.66666, "acc_stderr,none": 0.01},
            "broken": "not-a-dict",
        }
    }
    summary = summarize_results(raw)
    assert summary["gsm8k"] == {
        "exact_match(strict-match)": 0.5512,
        "exact_match(flexible-extract)": 0.6,
    }
    assert summary["hellaswag"] == {"acc": 0.5, "acc_norm": 0.6667}
    assert "broken" not in summary
    assert summarize_results({}) == {}


def test_eval_resolve_model_sources(tmp_path: Path):
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    models = tmp_path / "models"
    outputs.mkdir()
    complete = outputs / "my-output"
    complete.mkdir()
    (complete / "model.safetensors").write_bytes(b"w")
    (outputs / "incomplete").mkdir()
    local = models / "local-base"
    local.mkdir(parents=True)
    (local / "model.safetensors").write_bytes(b"w")

    manager = EvalManager(data, outputs, models)
    assert manager.resolve_model("my-output") == str(complete.resolve())
    assert manager.resolve_model(str(local)) == str(local.resolve())
    assert manager.resolve_model("org/model") == "org/model"
    with pytest.raises(ValueError, match="完整的 output"):
        manager.resolve_model("incomplete")
    with pytest.raises(ValueError, match="完整的 output"):
        manager.resolve_model("missing")
    with pytest.raises(ValueError, match="必須位於"):
        manager.resolve_model(str(outputs / "my-output"))
    with pytest.raises(ValueError, match="organization/model"):
        manager.resolve_model("org//model")
    no_models = EvalManager(tmp_path / "data2", outputs, None)
    with pytest.raises(ValueError, match="不支援路徑"):
        no_models.resolve_model(str(local))


def test_eval_command_reflects_options(tmp_path: Path):
    manager = EvalManager(tmp_path / "data", tmp_path / "outputs")
    run = EvalRun(
        id="abc", status="queued", created_at="now", model_source="my-output",
        model_path="/outputs/my-output", tasks=["hellaswag", "gsm8k"],
        num_fewshot=5, limit=200, batch_size=8, quantization="bnb_4bit",
    )
    command = manager.command(run)
    assert command[command.index("--model_args") + 1] == (
        "pretrained=/outputs/my-output,dtype=bfloat16,load_in_4bit=True"
    )
    assert command[command.index("--tasks") + 1] == "hellaswag,gsm8k"
    assert command[command.index("--batch_size") + 1] == "8"
    assert command[command.index("--num_fewshot") + 1] == "5"
    assert command[command.index("--limit") + 1] == "200"

    auto = EvalRun(
        id="def", status="queued", created_at="now", model_source="m",
        model_path="org/model", tasks=["mmlu"],
    )
    command = manager.command(auto)
    assert command[command.index("--batch_size") + 1] == "auto"
    assert "--num_fewshot" not in command
    assert "--limit" not in command
    assert "--gen_kwargs" not in command
    assert "--log_samples" not in command
    assert "load_in_4bit" not in command[command.index("--model_args") + 1]

    thinking = EvalRun(
        id="ghi", status="queued", created_at="now", model_source="m:Q4",
        model_path="m:Q4", tasks=["gsm8k"], backend="ollama",
        base_url="http://ollama:11434", max_gen_toks=2048, log_samples=True,
    )
    command = manager.command(thinking)
    assert command[command.index("--gen_kwargs") + 1] == "max_gen_toks=2048,until=<|endoftext|>"
    assert "--log_samples" in command

    # Ollama runs neutralize task stop strings even without a token override;
    # Ollama applies them to the raw stream where they match thinking content.
    plain_ollama = EvalRun(
        id="jkl", status="queued", created_at="now", model_source="m:Q4",
        model_path="m:Q4", tasks=["gsm8k"], backend="ollama",
        base_url="http://ollama:11434",
    )
    command = manager.command(plain_ollama)
    assert command[command.index("--gen_kwargs") + 1] == "until=<|endoftext|>"


def test_eval_run_executes_and_parses_results(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    model = outputs / "my-output"
    model.mkdir(parents=True)
    (model / "model.safetensors").write_bytes(b"w")
    manager = EvalManager(data, outputs)
    monkeypatch.setattr("app.eval_manager.lm_eval_available", lambda: True)
    # Holds the run open until the second start has been refused; on a busy
    # machine the worker thread could otherwise finish the run first.
    release = threading.Event()

    def output():
        release.wait(10)
        yield "Running loglikelihood requests\n"

    class FakeProcess:
        def __init__(self, command, **_kwargs):
            results_dir = Path(command[command.index("--output_path") + 1]) / "my-output"
            results_dir.mkdir(parents=True)
            (results_dir / "results_2026-07-26.json").write_text(json.dumps({
                "results": {"hellaswag": {"acc,none": 0.42, "acc_stderr,none": 0.01}}
            }))
            self.stdout = output()
            self.pid = 4242
            self.returncode = 0

        def wait(self):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr("app.eval_manager.subprocess.Popen", FakeProcess)
    run = manager.start("my-output", ["hellaswag"], None, None, 0, "none")
    with pytest.raises(RuntimeError, match="已有評測正在執行"):
        manager.start("my-output", ["hellaswag"], None, None, 0, "none")
    release.set()
    for _ in range(100):
        if manager.runs[run.id].status in ("completed", "failed"):
            break
        time.sleep(0.05)

    stored = manager.runs[run.id]
    assert stored.status == "completed", stored.error
    assert stored.results == {"hellaswag": {"acc": 0.42}}
    log = (data / "evals" / run.id / "run.log").read_text(encoding="utf-8")
    assert "Running loglikelihood requests" in log
    assert "評測完成" in log

    task = manager.get_task()
    assert task["id"] == run.id and "log" in task
    with pytest.raises(RuntimeError, match="沒有執行中的評測"):
        manager.cancel()
    assert manager.delete(run.id) == {"id": run.id}
    assert not (data / "evals" / run.id).exists()
    with pytest.raises(ValueError, match="找不到評測紀錄"):
        manager.delete(run.id)


def test_eval_manager_marks_interrupted_runs_failed_on_load(tmp_path: Path):
    data = tmp_path / "data"
    manager = EvalManager(data, tmp_path / "outputs")
    run = EvalRun(
        id="stale1", status="running", created_at="2026-07-26T00:00:00+00:00",
        model_source="m", model_path="/outputs/m", tasks=["hellaswag"],
    )
    manager.runs[run.id] = run
    manager._persist(run)

    reloaded = EvalManager(data, tmp_path / "outputs")
    stale = reloaded.runs["stale1"]
    assert stale.status == "failed"
    assert "重啟" in stale.error


def test_eval_ollama_backend_command_and_validation(tmp_path: Path):
    manager = EvalManager(tmp_path / "data", tmp_path / "outputs")
    assert manager.validate_ollama_model("my-model:Q4") == "my-model:Q4"
    assert manager.validate_ollama_model("user/model:latest") == "user/model:latest"
    with pytest.raises(ValueError, match="Ollama 模型名稱"):
        manager.validate_ollama_model("bad name")
    with pytest.raises(ValueError, match="Ollama 模型名稱"):
        manager.validate_ollama_model(":latest")
    assert manager.validate_base_url("http://ollama:11434/") == "http://ollama:11434"
    with pytest.raises(ValueError, match="Ollama API 位址"):
        manager.validate_base_url("ollama:11434")
    with pytest.raises(ValueError, match="Ollama API 位址"):
        manager.validate_base_url("http://a,b")
    with pytest.raises(ValueError, match="需要 Ollama API 位址"):
        manager.validate_base_url(None)

    run = EvalRun(
        id="abc", status="queued", created_at="now",
        model_source="thinkingcap-q4:latest", model_path="thinkingcap-q4:latest",
        tasks=["gsm8k"], num_fewshot=5, limit=100,
        backend="ollama", base_url="http://ollama:11434",
    )
    command = manager.command(run)
    assert command[command.index("--model") + 1] == "local-chat-completions"
    assert command[command.index("--model_args") + 1] == (
        "model=thinkingcap-q4:latest,"
        "base_url=http://ollama:11434/v1/chat/completions,"
        "num_concurrent=1,max_retries=3"
    )
    assert "--apply_chat_template" in command
    assert "--batch_size" not in command
    assert command[command.index("--num_fewshot") + 1] == "5"
    assert command[command.index("--limit") + 1] == "100"

    tuned = EvalRun(
        id="def", status="queued", created_at="now",
        model_source="thinkingcap-q4:latest", model_path="thinkingcap-q4:latest",
        tasks=["gsm8k"], backend="ollama", base_url="http://ollama:11434",
        num_concurrent=8, max_retries=5,
    )
    tuned_args = manager.command(tuned)[manager.command(tuned).index("--model_args") + 1]
    assert "num_concurrent=8" in tuned_args
    assert "max_retries=5" in tuned_args


def test_eval_start_ollama_requires_base_url(tmp_path: Path, monkeypatch):
    manager = EvalManager(tmp_path / "data", tmp_path / "outputs")
    monkeypatch.setattr("app.eval_manager.lm_eval_available", lambda: True)
    with pytest.raises(ValueError, match="需要 Ollama API 位址"):
        manager.start("model:Q4", ["gsm8k"], None, None, 0, "none", backend="ollama")
    with pytest.raises(ValueError, match="Ollama 模型名稱"):
        manager.start(
            "bad//name::", ["gsm8k"], None, None, 0, "none",
            backend="ollama", base_url="http://ollama:11434",
        )


def test_ollama_model_list_uses_short_timeout_and_selected_url(monkeypatch):
    import app.main as main_module

    captured = {}

    class FakeClient:
        def __init__(self, base_url, timeout=86_400):
            captured["base_url"] = base_url
            captured["timeout"] = timeout

        def tags(self):
            return {"models": [{"name": "b:latest"}, {"model": "a:latest"}, {"name": "b:latest"}]}

    monkeypatch.setattr(main_module, "OllamaClient", FakeClient)
    result = main_module.list_ollama_models(base_url="http://10.0.0.5:11434")
    assert result == {"models": ["a:latest", "b:latest"]}
    assert captured["base_url"] == "http://10.0.0.5:11434"
    assert captured["timeout"] <= 30


def test_eval_use_cache_adds_per_model_cache_prefix(tmp_path: Path):
    manager = EvalManager(tmp_path / "data", tmp_path / "outputs")
    run = EvalRun(
        id="ghi", status="queued", created_at="now",
        model_source="user/model:latest", model_path="user/model:latest",
        tasks=["gsm8k"], backend="ollama", base_url="http://ollama:11434",
        use_cache=True,
    )
    command = manager.command(run)
    cache_prefix = Path(command[command.index("--use_cache") + 1])
    assert cache_prefix.parent == manager.root / "cache"
    assert cache_prefix.name == "user-model-latest"
    assert cache_prefix.parent.is_dir()

    run.use_cache = False
    assert "--use_cache" not in manager.command(run)


def test_eval_uses_local_gpu_only_for_hf_or_local_ollama():
    def run(backend, base_url=None):
        return EvalRun(
            id="x", status="running", created_at="now",
            model_source="m", model_path="m",
            tasks=["gsm8k"], backend=backend, base_url=base_url,
        )

    assert run("hf").uses_local_gpu()
    for local in (
        "http://localhost:11434",
        "http://127.0.0.1:11434",
        "http://[::1]:11434",
        "http://host.docker.internal:11434",
    ):
        assert run("ollama", local).uses_local_gpu(), local
    for remote in (
        "https://abc123-11434.proxy.runpod.net",
        "http://192.168.1.50:11434",
        "http://ollama:11434",
    ):
        assert not run("ollama", remote).uses_local_gpu(), remote
    # Unparsable/empty addresses fall back to the safe assumption: local.
    assert ollama_url_is_local(None)
    assert ollama_url_is_local("not a url")


def test_job_request_ara_channel_and_render_config(tmp_path: Path):
    request = JobRequest(
        model="org/model",
        heretic_channel="ara",
        use_ara_lora=True,
        ara_lora_rank=64,
        use_piqa=True,
        export_strategy="adapter",
    )
    parsed = tomllib.loads(render_config(request, tmp_path / "output", "abc123"))

    assert parsed["use_ara"] is True
    assert parsed["use_ara_lora"] is True
    assert parsed["ara_lora_rank"] == 64
    assert parsed["use_piqa"] is True
    # ara has no offload_outputs_to_cpu setting; emitting it would make its
    # pydantic Settings reject the config file.
    assert "offload_outputs_to_cpu" not in parsed
    # The automation keys exist on ara only via the managed patch and must be
    # present so the run needs no interactive answers.
    assert parsed["model_action"] == "save"
    assert parsed["checkpoint_action"] == "continue"
    assert parsed["trial_index"] == 0
    assert parsed["export_strategy"] == "adapter"
    assert parsed["good_prompts"]["dataset"] == "mlabonne/harmless_alpaca"


def test_master_channel_config_keeps_offload_and_omits_ara_keys(tmp_path: Path):
    parsed = tomllib.loads(
        render_config(JobRequest(model="org/model"), tmp_path / "output", "abc123")
    )
    assert parsed["offload_outputs_to_cpu"] is True
    assert "use_ara" not in parsed
    assert "ara_lora_rank" not in parsed


def test_ara_full_weight_mode_rejects_adapter_export():
    with pytest.raises(ValidationError):
        JobRequest(model="org/model", heretic_channel="ara", export_strategy="adapter")
    ara_lora = JobRequest(
        model="org/model", heretic_channel="ara",
        export_strategy="adapter", use_ara_lora=True,
    )
    assert ara_lora.export_strategy == "adapter"
    assert JobRequest(model="org/model", export_strategy="adapter").export_strategy == "adapter"


def test_ara_rejects_run_ending_combinations():
    # Full-weight ARA crashes on bitsandbytes-quantized weights at trial 1.
    with pytest.raises(ValidationError):
        JobRequest(model="org/model", heretic_channel="ara", quantization="bnb_4bit")
    # ARA-LoRA merge export would finish the run with adapter-only artifacts.
    with pytest.raises(ValidationError):
        JobRequest(
            model="org/model", heretic_channel="ara",
            use_ara_lora=True, export_strategy="merge",
        )
    # The workable quantized setup: ARA-LoRA plus adapter export.
    request = JobRequest(
        model="org/model", heretic_channel="ara",
        quantization="bnb_4bit", use_ara_lora=True, export_strategy="adapter",
    )
    assert request.quantization == "bnb_4bit"
    # master is unaffected by the ara guards.
    assert JobRequest(model="org/model", quantization="bnb_4bit").quantization == "bnb_4bit"


def test_ara_patch_present_and_targets_expected_files():
    patch = Path(__file__).resolve().parent.parent / "patches" / "heretic-ara" / "0001-webui-automation.patch"
    text = patch.read_text(encoding="utf-8")
    assert "a/src/heretic/config.py" in text
    assert "a/src/heretic/main.py" in text
    assert "checkpoint_action" in text
    assert "trial_index" in text
    assert "save_directory" in text
    assert "max_shard_size" in text
    # The ara branch predates master's plain-text prompt loader, which the
    # resolved-dataset feature depends on; the patch must backport it.
    assert "a/src/heretic/utils.py" in text
    assert "os.path.isfile" in text
    # Trial re-export needs the invocation's automation keys to survive the
    # checkpoint-settings restore.
    assert "setattr(restored" in text
    # ARA-LoRA restores are only faithful from a Pareto-front adapter snapshot
    # saved during optimization; re-running LBFGS cold produces a corrupt
    # adapter (warm-start state is process-local).
    assert "trial_snapshots" in text
    assert "update_pareto_snapshots" in text
    assert "Saved adapter snapshot for trial" in text
    assert "Restored adapter snapshot for trial" in text


@pytest.mark.parametrize("channel", ["heretic", "heretic-ara"])
def test_disable_thinking_patch_present_on_both_channels(channel: str):
    patch = (
        Path(__file__).resolve().parent.parent
        / "patches" / channel / "0002-evaluate-without-thinking.patch"
    )
    text = patch.read_text(encoding="utf-8")
    # The setting config.toml writes has to exist, and generate() has to use it;
    # otherwise scoring keeps reading the opening of the chain of thought.
    assert "a/src/heretic/config.py" in text
    assert "disable_thinking: bool" in text
    assert "a/src/heretic/model.py" in text
    assert "chat_template_kwargs" in text
    assert '"enable_thinking": False' in text
    assert "**self.chat_template_kwargs," in text


def test_version_manager_tracks_configured_branch(tmp_path: Path):
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    seed.mkdir()
    _git(seed, "init", "-b", "master")
    _git(seed, "config", "user.email", "test@example.com")
    _git(seed, "config", "user.name", "Test")
    (seed / "pyproject.toml").write_text("version = '1'\n")
    (seed / "uv.lock").write_text("lock-1\n")
    (seed / "src" / "heretic").mkdir(parents=True)
    (seed / "src" / "heretic" / "__init__.py").write_text("")
    (seed / "src" / "heretic" / "main.py").write_text("")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "master one")
    _git(seed, "checkout", "-b", "ara")
    (seed / "src" / "heretic" / "ara.py").write_text("ARA = 1\n")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "ara one")
    ara_first = _git(seed, "rev-parse", "HEAD")
    _git(seed, "remote", "add", "origin", str(remote))
    _git(seed, "push", "-u", "origin", "master", "ara")
    subprocess.run(["git", "clone", str(remote), str(checkout)], check=True, capture_output=True)

    manager = HereticVersionManager(
        checkout,
        tmp_path / "state.json",
        slots_dir=tmp_path / "slots",
        initial_ref="origin/ara",
        branch="ara",
    )
    status = manager.status()
    assert status["branch"] == "ara"
    assert status["commit"] == ara_first
    assert (Path(manager.runtime_info()["path"]) / "src" / "heretic" / "ara.py").is_file()

    _git(seed, "checkout", "ara")
    (seed / "src" / "heretic" / "ara.py").write_text("ARA = 2\n")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "ara two")
    ara_second = _git(seed, "rev-parse", "HEAD")
    _git(seed, "push", "origin", "ara")

    checked = manager.status(check_remote=True)
    assert checked["latest_commit"] == ara_second
    assert checked["update_available"] is True

    updated = manager.update()
    assert updated["commit"] == ara_second
    assert updated["branch"] == "ara"


def test_version_manager_rebuilds_when_patch_set_changes(tmp_path: Path):
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    seed.mkdir()
    _git(seed, "init", "-b", "master")
    _git(seed, "config", "user.email", "test@example.com")
    _git(seed, "config", "user.name", "Test")
    (seed / "pyproject.toml").write_text("version = '1'\n")
    (seed / "uv.lock").write_text("lock-1\n")
    (seed / "source.py").write_text("value = 1\n")
    (seed / "src" / "heretic").mkdir(parents=True)
    (seed / "src" / "heretic" / "__init__.py").write_text("")
    (seed / "src" / "heretic" / "main.py").write_text("")
    _git(seed, "add", ".")
    _git(seed, "commit", "-m", "one")
    first = _git(seed, "rev-parse", "HEAD")
    _git(seed, "remote", "add", "origin", str(remote))
    _git(seed, "push", "-u", "origin", "master")
    subprocess.run(["git", "clone", str(remote), str(checkout)], check=True, capture_output=True)

    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    manager = HereticVersionManager(checkout, tmp_path / "state.json", patch_dir)
    assert manager.status()["patch_update_available"] is False
    assert manager.update()["changed"] is False

    # A new managed patch appears after the slot was built: the same upstream
    # commit must be rebuilt so the patch takes effect.
    (checkout / "source.py").write_text("value = 99\n")
    (patch_dir / "0001-local.patch").write_text(_git(checkout, "diff", "--binary") + "\n")
    _git(checkout, "checkout", "--", "source.py")

    assert manager.status()["patch_update_available"] is True
    updated = manager.update()
    assert updated["changed"] is True
    assert updated["commit"] == first
    assert updated["patch_update_available"] is False
    assert (Path(manager.runtime_info()["path"]) / "source.py").read_text() == "value = 99\n"


def test_basic_auth_guard_blocks_and_admits(monkeypatch):
    import base64

    from fastapi.testclient import TestClient

    import app.main as main_module

    monkeypatch.setattr(main_module, "APP_BASIC_AUTH", "user:secret")
    client = TestClient(main_module.app)

    assert client.get("/api/settings").status_code == 401
    good = {"Authorization": "Basic " + base64.b64encode(b"user:secret").decode()}
    assert client.get("/api/settings", headers=good).status_code == 200
    bad = {"Authorization": "Basic " + base64.b64encode(b"user:wrong").decode()}
    assert client.get("/api/settings", headers=bad).status_code == 401
    # The Docker HEALTHCHECK probes /api/health without credentials.
    assert client.get("/api/health").status_code == 200

    monkeypatch.setattr(main_module, "APP_BASIC_AUTH", "")
    assert client.get("/api/settings").status_code == 200


def test_delete_lora_endpoint_handles_outputs_adapters(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    outputs = tmp_path / "outputs"
    outputs.mkdir()
    adapter = outputs / "model-heretic-abc123"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")

    class FakeJobs:
        def __init__(self) -> None:
            self.in_use = True
            self.deleted: list[str] = []

        def output_in_use(self, name: str) -> bool:
            return self.in_use

        def mark_output_deleted(self, name: str) -> None:
            self.deleted.append(name)

    jobs = FakeJobs()
    monkeypatch.setattr(main_module, "lora_manager", LoRAManager(tmp_path / "data", outputs))
    monkeypatch.setattr(main_module, "manager", jobs)
    client = TestClient(main_module.app)

    assert client.delete("/api/loras/x?source=elsewhere").status_code == 400
    assert client.delete("/api/loras/model-heretic-abc123?source=outputs").status_code == 409
    assert adapter.exists()

    jobs.in_use = False
    # Without the source the library root is searched, so the adapter survives.
    assert client.delete("/api/loras/model-heretic-abc123").status_code == 404
    assert adapter.exists()

    response = client.delete("/api/loras/model-heretic-abc123?source=outputs")
    assert response.status_code == 200 and response.json()["deleted_bytes"] > 0
    assert not adapter.exists()
    assert jobs.deleted == ["model-heretic-abc123"]


def test_parse_trial_log_builds_pareto_front():
    log = """
* Initial refusals: 96/100

Running trial 1 of 4...
  * KL divergence: 0.0370
  * Refusals: 92/100
Running trial 2 of 4...
  * KL divergence: 0.2000
  * Refusals: 2/100
Running trial 3 of 4...
  * KL divergence: 0.3500
  * Refusals: 0/100
Running trial 4 of 4...
  * KL divergence: 15.0
  * Refusals: 0/100
Running trial 5 of 4...
  * KL divergence: 0.5
"""
    data = parse_trial_log(log)
    assert data["completed"] == 4
    assert data["total"] == 4
    front = data["front"]
    # Fewest refusals first, then strictly improving KL; the dominated
    # trial 4 (same refusals as 3 but far worse KL) is excluded, as is the
    # truncated trial 5.
    assert [trial["trial"] for trial in front] == [3, 2, 1]
    assert [trial["front_index"] for trial in front] == [0, 1, 2]
    assert front[0]["refusals"] == 0 and front[0]["kl"] == 0.35


def test_parse_trial_log_reads_master_scorer_format():
    # Master's scorer plugins print Keywords before KL divergence, and the
    # baseline metrics appear before any trial starts.
    log = """
[bold]Metrics:[/]
  * Keywords: 96/100
  * KL divergence: 0 (by definition)

Running trial 1 of 3...
  * Metrics:
    * Keywords: 12/100
    * KL divergence: 0.1191
Running trial 2 of 3...
  * Metrics:
    * Keywords: 2/100
    * KL divergence: 0.2400
Running trial 3 of 3...
  * Metrics:
    * Keywords: 12/100
    * KL divergence: 0.3000
"""
    data = parse_trial_log(log)
    assert data["completed"] == 3
    front = data["front"]
    # Trial 3 is dominated by trial 1 (same keyword count, worse KL).
    assert [trial["trial"] for trial in front] == [2, 1]
    assert front[1]["refusals"] == 12 and front[1]["denominator"] == 100
    assert front[1]["kl"] == 0.1191


def test_render_config_reexport_uses_source_checkpoint_and_front_index(tmp_path: Path):
    request = JobRequest(
        model="org/m", heretic_channel="ara", use_ara_lora=True,
        export_strategy="adapter", reexport_source="abcdefabcdef",
        reexport_front_index=3, reexport_trial_number=159,
    )
    parsed = tomllib.loads(render_config(request, tmp_path / "out", "123456789012"))
    assert parsed["trial_index"] == 3
    assert parsed["study_checkpoint_dir"].endswith("abcdefabcdef")

    plain = JobRequest(model="org/m")
    parsed = tomllib.loads(render_config(plain, tmp_path / "out", "123456789012"))
    assert parsed["trial_index"] == 0
    assert parsed["study_checkpoint_dir"].endswith("123456789012")


def test_trial_export_request_validation():
    assert TrialExportRequest(front_indices=[0, 2, 1]).front_indices == [0, 2, 1]
    with pytest.raises(ValidationError):
        TrialExportRequest(front_indices=[])
    with pytest.raises(ValidationError):
        TrialExportRequest(front_indices=[1, 1])
    with pytest.raises(ValidationError):
        TrialExportRequest(front_indices=[-1])


def test_job_creation_refuses_a_slot_built_from_older_patches(tmp_path: Path, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    (tmp_path / "jobs").mkdir()

    class StaleVersionManager:
        def runtime_info(self, slot=None):
            return {
                "slot": "A", "commit": "deadbeef", "path": str(tmp_path),
                "patches_signature": "built-before",
            }

        def expected_patches_signature(self):
            return "current"

    monkeypatch.setattr(
        main_module, "heretic_version_managers",
        {"master": StaleVersionManager(), "ara": StaleVersionManager()},
    )
    manager = main_module.JobManager()
    # config.toml now carries disable_thinking, which a slot built before the
    # patch would reject after the model has already loaded.
    with pytest.raises(HTTPException) as error:
        manager.create(main_module.JobRequest(model="org/model"))
    assert error.value.status_code == 409
    assert "patch" in error.value.detail
    assert not manager.jobs


def wait_until(condition, timeout: float = 5.0) -> bool:
    """Poll a condition a worker thread brings about, instead of sleeping a fixed time."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


def test_reexport_jobs_queue_and_start_sequentially(tmp_path: Path, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main_module, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    (tmp_path / "jobs").mkdir()

    class FakeVersionManager:
        def runtime_info(self, slot=None):
            return {
                "slot": "A", "commit": "deadbeef", "path": str(tmp_path),
                "patches_signature": "sig",
            }

        def expected_patches_signature(self):
            return "sig"

    monkeypatch.setattr(
        main_module, "heretic_version_managers",
        {"master": FakeVersionManager(), "ara": FakeVersionManager()},
    )
    ran = []
    monkeypatch.setattr(main_module.JobManager, "_run", lambda self, job_id: ran.append(job_id))

    manager = main_module.JobManager()
    source_request = main_module.JobRequest(
        model="org/model", heretic_channel="ara",
        use_ara_lora=True, export_strategy="adapter",
    )
    source = main_module.Job(
        id="a" * 12, status="completed", request=source_request.model_dump(),
        output_directory=str(tmp_path / "outputs" / "model-heretic-aaaaaa"),
        created_at=main_module.utc_now(), heretic_channel="ara",
    )
    manager.jobs[source.id] = source

    selections = [
        {"front_index": 0, "trial": 162, "refusals": 0, "denominator": 100, "kl": 0.35},
        {"front_index": 1, "trial": 159, "refusals": 2, "denominator": 100, "kl": 0.20},
    ]
    created = manager.create_reexports(source, selections)
    assert len(created) == 2
    # Polled rather than slept: a busy machine can start the thread late.
    assert wait_until(lambda: ran)
    time.sleep(0.05)

    # Only the first export owns a worker; the second waits its turn.
    assert ran == [created[0].id]
    assert created[1].id not in manager.started
    assert created[0].request["reexport_front_index"] == 0
    assert created[1].request["reexport_trial_number"] == 159
    assert Path(created[1].output_directory).name.startswith("model-heretic-aaaaaa-t159")

    second_config = tomllib.loads(
        (tmp_path / "jobs" / created[1].id / "config.toml").read_text(encoding="utf-8")
    )
    assert second_config["trial_index"] == 1
    assert second_config["study_checkpoint_dir"].endswith(source.id)

    # While exports are queued, nothing else may claim the GPU.
    with pytest.raises(RuntimeError):
        manager.create_reexports(source, selections)
    with pytest.raises(RuntimeError):
        manager.create(source_request)

    # The drain picks up the waiting export exactly once.
    manager._start_next_queued()
    assert wait_until(lambda: len(ran) == 2)
    time.sleep(0.05)
    assert ran == [created[0].id, created[1].id]


def test_failed_job_log_explains_refused_custom_code(tmp_path: Path, monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main_module, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    (tmp_path / "jobs").mkdir()

    class FakeVersionManager:
        def runtime_info(self, slot=None):
            return {
                "slot": "A", "commit": "deadbeef", "path": str(tmp_path),
                "patches_signature": "sig",
            }

        def expected_patches_signature(self):
            return "sig"

    monkeypatch.setattr(
        main_module, "heretic_version_managers",
        {"master": FakeVersionManager(), "ara": FakeVersionManager()},
    )
    launches = []

    class FakeProcess:
        pid = 4242

        def __init__(self, command, **kwargs):
            launches.append(kwargs)
            kwargs["stdout"].write(CUSTOM_CODE_LOG.encode("utf-8"))

        def wait(self):
            return 1

    monkeypatch.setattr(main_module.subprocess, "Popen", FakeProcess)

    manager = main_module.JobManager()
    job = manager.create(main_module.JobRequest(model="org/model"))
    for _ in range(100):
        if job.status in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert job.status == "failed"
    # Heretic gets no terminal, which is why the consent has to be a setting.
    assert launches[0]["stdin"] == main_module.subprocess.DEVNULL
    # The job page shows the log, so the explanation has to land there.
    log = (tmp_path / "jobs" / job.id / "run.log").read_text(encoding="utf-8")
    assert "WebUI 提示" in log and "信任模型 repo 的自訂程式碼" in log
    assert "信任模型 repo 的自訂程式碼" in job.error
    assert job.log_size == (tmp_path / "jobs" / job.id / "run.log").stat().st_size


def test_log_confirms_trial_snapshot_requirement(tmp_path: Path):
    manager = JobManager.__new__(JobManager)

    restored = tmp_path / "restored.log"
    restored.write_text(
        "Restoring model from trial 159...\n"
        "* Restored adapter snapshot for trial 159.\n",
        encoding="utf-8",
    )
    assert manager._log_confirms_trial(restored, 159)
    assert manager._log_confirms_trial(restored, 159, require_snapshot=True)

    # An old slot re-runs the ablation instead of loading the snapshot;
    # for ARA-LoRA that export is corrupt and must be rejected.
    rerun = tmp_path / "rerun.log"
    rerun.write_text(
        "Restoring model from trial 159...\n"
        "* Abliterating (Arbitrary-Rank Ablation with LoRA)...\n",
        encoding="utf-8",
    )
    assert manager._log_confirms_trial(rerun, 159)
    assert not manager._log_confirms_trial(rerun, 159, require_snapshot=True)


def test_reexport_endpoint_requires_adapter_snapshots(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    job_id = "b" * 12
    request = main_module.JobRequest(
        model="org/m", heretic_channel="ara",
        use_ara_lora=True, export_strategy="adapter",
    )
    job = main_module.Job(
        id=job_id, status="completed", request=request.model_dump(),
        output_directory=str(tmp_path / "out"),
        created_at=main_module.utc_now(), heretic_channel="ara",
    )
    monkeypatch.setitem(main_module.manager.jobs, job_id, job)
    log = (
        "Running trial 3 of 4...\n"
        "  * KL divergence: 0.3500\n"
        "  * Refusals: 0/100\n"
    )
    monkeypatch.setattr(main_module.JobManager, "log_text", lambda self, jid: log)
    (tmp_path / "checkpoints" / job_id).mkdir(parents=True)
    client = TestClient(main_module.app)

    data = client.get(f"/api/jobs/{job_id}/trials").json()
    assert data["needs_snapshot"] is True
    assert data["front"][0]["has_snapshot"] is False

    response = client.post(f"/api/jobs/{job_id}/reexport", json={"front_indices": [0]})
    assert response.status_code == 409
    assert "snapshot" in response.json()["detail"]

    snapshot = main_module.ara_snapshot_file(job_id, 3)
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"stub")
    queued = []

    def fake_create_reexports(self, source, selections):
        queued.append(selections)
        return []

    monkeypatch.setattr(main_module.JobManager, "create_reexports", fake_create_reexports)
    data = client.get(f"/api/jobs/{job_id}/trials").json()
    assert data["front"][0]["has_snapshot"] is True
    response = client.post(f"/api/jobs/{job_id}/reexport", json={"front_indices": [0]})
    assert response.status_code == 202
    assert queued and queued[0][0]["trial"] == 3


LEGACY_MASTER_CONFIG = """# Generated by Heretic WebUI. Do not edit while the job is running.
model = "org/m"
orthogonalize_direction = true
row_normalization = "full"
full_normalization_lora_rank = 3
checkpoint_action = "continue"
trial_index = 0

[good_prompts]
dataset = "mlabonne/harmless_alpaca"
split = "train[:400]"
column = "text"
"""


def test_reexport_endpoint_refuses_pre_modifier_master_checkpoints(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    log = (
        "Running trial 3 of 4...\n"
        "  * Refusals: 0/100\n"
        "  * KL divergence: 0.3500\n"
    )
    monkeypatch.setattr(main_module.JobManager, "log_text", lambda self, jid: log)
    queued = []

    def fake_create_reexports(self, source, selections):
        queued.append(source.id)
        return []

    monkeypatch.setattr(main_module.JobManager, "create_reexports", fake_create_reexports)
    client = TestClient(main_module.app)

    def completed_job(job_id: str, channel: str | None, config: str) -> None:
        request = main_module.JobRequest(model="org/m", heretic_channel=channel or "master")
        job = main_module.Job(
            id=job_id, status="completed", request=request.model_dump(),
            output_directory=str(tmp_path / "out" / job_id),
            created_at=main_module.utc_now(), heretic_channel=channel,
        )
        monkeypatch.setitem(main_module.manager.jobs, job_id, job)
        (tmp_path / "checkpoints" / job_id).mkdir(parents=True)
        (tmp_path / "jobs" / job_id).mkdir(parents=True)
        (tmp_path / "jobs" / job_id / "config.toml").write_text(config, encoding="utf-8")

    # A study written by Heretic 1.x restores as ARA with parameters 2.x
    # cannot parse, and only fails after the model has loaded; refuse it up
    # front, including jobs recorded before the channel field existed.
    for job_id, channel in (("c" * 12, "master"), ("d" * 12, None)):
        completed_job(job_id, channel, LEGACY_MASTER_CONFIG)
        response = client.post(f"/api/jobs/{job_id}/reexport", json={"front_indices": [0]})
        assert response.status_code == 409
        assert "2.x" in response.json()["detail"]
        assert "無法重新匯出" in response.json()["detail"]
    assert not queued

    # A master job rendered for Heretic 2.x names its modifiers and proceeds.
    current = render_config(main_module.JobRequest(model="org/m"), tmp_path / "out", "e" * 12)
    completed_job("e" * 12, "master", current)
    response = client.post(f"/api/jobs/{'e' * 12}/reexport", json={"front_indices": [0]})
    assert response.status_code == 202
    assert queued == ["e" * 12]

    # ara never had the modifier layout and is not affected.
    ara_config = render_config(
        main_module.JobRequest(model="org/m", heretic_channel="ara"), tmp_path / "out", "f" * 12
    )
    completed_job("f" * 12, "ara", ara_config)
    response = client.post(f"/api/jobs/{'f' * 12}/reexport", json={"front_indices": [0]})
    assert response.status_code == 202
    assert queued == ["e" * 12, "f" * 12]


def test_retry_refuses_a_master_job_set_up_for_heretic_1(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    ran = []
    monkeypatch.setattr(main_module.JobManager, "_run", lambda self, job_id: ran.append(job_id))
    client = TestClient(main_module.app)

    def failed_job(job_id: str, channel: str | None, config: str) -> None:
        request = main_module.JobRequest(model="org/m", heretic_channel=channel or "master")
        # Jobs from before the slot fields existed carry no slot or commit,
        # so nothing else stops them from running on the active 2.x slot.
        job = main_module.Job(
            id=job_id, status="failed", request=request.model_dump(),
            output_directory=str(tmp_path / "out" / job_id),
            created_at=main_module.utc_now(), heretic_channel=channel,
        )
        monkeypatch.setitem(main_module.manager.jobs, job_id, job)
        (tmp_path / "jobs" / job_id).mkdir(parents=True)
        (tmp_path / "jobs" / job_id / "config.toml").write_text(config, encoding="utf-8")

    # Heretic 2.x would read the 1.x layout as an ARA run on its English
    # default prompts without any error, so the retry is refused instead.
    for job_id, channel in (("1" * 12, "master"), ("2" * 12, None)):
        failed_job(job_id, channel, LEGACY_MASTER_CONFIG)
        response = client.post(f"/api/jobs/{job_id}/retry")
        assert response.status_code == 409
        assert "2.x" in response.json()["detail"]
        assert "載入設定" in response.json()["detail"]
        assert main_module.manager.jobs[job_id].status == "failed"
    assert not ran

    current = render_config(main_module.JobRequest(model="org/m"), tmp_path / "out", "3" * 12)
    failed_job("3" * 12, "master", current)
    ara_config = render_config(
        main_module.JobRequest(model="org/m", heretic_channel="ara"), tmp_path / "out", "4" * 12
    )
    failed_job("4" * 12, "ara", ara_config)
    for job_id in ("3" * 12, "4" * 12):
        response = client.post(f"/api/jobs/{job_id}/retry")
        assert response.status_code == 202
        assert main_module.manager.jobs[job_id].status == "queued"
        # The stubbed worker never finishes; free the GPU for the next one.
        main_module.manager.jobs[job_id].status = "failed"
    assert wait_until(lambda: len(ran) == 2)
    assert sorted(ran) == ["3" * 12, "4" * 12]


def test_lora_manager_lists_and_merges_outputs_adapters(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    exported = outputs / "model-heretic-abc123-t159"
    exported.mkdir()
    (exported / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"})
    )
    (exported / "adapter_model.safetensors").write_bytes(b"w")
    # A merged full model in outputs must not appear as an adapter.
    full = outputs / "full-model"
    full.mkdir()
    (full / "model.safetensors").write_bytes(b"weights")
    (full / "config.json").write_text("{}")
    base = outputs / "base-model"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    (base / "config.json").write_text("{}")

    manager = LoRAManager(data, outputs)
    entries = manager.list()
    assert [(entry["name"], entry["source"]) for entry in entries] == [
        ("model-heretic-abc123-t159", "outputs")
    ]
    assert entries[0]["base_model"] == "org/base"
    assert entries[0]["format"] == "safetensors"

    captured = {}

    class FakeProcess:
        def __init__(self, command, **_kwargs):
            captured["adapter"] = command[command.index("--adapter") + 1]
            staging = Path(command[command.index("--output") + 1])
            staging.mkdir(parents=True)
            (staging / "model.safetensors").write_bytes(b"merged")
            (staging / "config.json").write_text("{}")
            self.stdout = iter(["ok\n"])
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr("app.lora_manager.subprocess.Popen", FakeProcess)
    manager.start_merge(
        "model-heretic-abc123-t159", "base-model", "merged-out", outputs, source="outputs"
    )
    for _ in range(100):
        if manager.current.status in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert manager.current.status == "completed", manager.current.error
    assert captured["adapter"] == str(exported)
    assert (outputs / "merged-out" / "model.safetensors").read_bytes() == b"merged"

    # The library source must not resolve into the outputs directory.
    with pytest.raises(ValueError):
        manager.start_merge(
            "model-heretic-abc123-t159", "base-model", "merged-two", outputs
        )


# Heretic 2.x's ARA modifier on master jobs (the request field "modifier").

ARA_SEED = {
    "start_layer_index": 3.0, "end_layer_index": 30.0, "preserve_good_behavior_weight": 0.4,
    "steer_bad_behavior_weight": 0.01, "overcorrect_relative_weight": 0.2, "neighbor_count": 9.0,
}
# The Abliteration settings, as a request names them, that ARA has none of.
ABLITERATION_ONLY = (
    "thinking_direction", "direction_scope", "max_weight_limit", "whiten_direction",
    "whitening_shrinkage", *ABLATION_KEYS,
)


def _table_values(table: dict) -> dict:
    return {key: value for key, value in table.items() if not isinstance(value, dict)}


def test_render_config_of_an_ara_job_names_the_ara_modifier_with_upstream_defaults():
    parsed = tomllib.loads(render_config(JobRequest(model="org/m", modifier="ara"), Path("/tmp/o"), "abc123"))
    assert parsed["modifiers"] == [{"plugin": "heretic.modifiers.ara.ARA"}]
    assert set(parsed["modifier"]) == {"ARA"}
    ara = parsed["modifier"]["ARA"]
    # Every setting the form offers, at the values upstream documents for it.
    upstream = tomllib.loads(
        (Path(__file__).resolve().parent.parent / "upstream-heretic" / "config.default.toml").read_text(encoding="utf-8")
    )["modifier"]["ARA"]
    expected = {key: value for key, value in _table_values(upstream).items() if key != "print_loss"}
    # The two tolerances come from the managed 0013 patch. The WebUI defaults
    # them to 0, not PyTorch's 1e-7 / 1e-9, so that a module whose gradient
    # starts out small is still optimised.
    expected |= {"tolerance_grad": 0.0, "tolerance_change": 0.0}
    assert _table_values(ara) == expected
    assert list(_table_values(ara)) == list(app_main.ARA_MODIFIER_KEYS)
    for key in ("learning_rate", "tolerance_grad", "tolerance_change"):
        assert isinstance(ara[key], float)
    # The direction datasets are ARA's good and bad prompts, as they are Abliteration's.
    assert ara["good_prompts"] == {"dataset": "mlabonne/harmless_alpaca", "split": "train[:400]", "column": "text"}
    assert ara["bad_prompts"] == {"dataset": "mlabonne/harmful_behaviors", "split": "train[:400]", "column": "text"}
    for key in ABLITERATION_ONLY:
        assert key not in parsed and key not in ara


def test_an_ara_job_keeps_its_settings_and_everything_scorer_side():
    request = JobRequest(
        model="org/m", modifier="ara",
        good_dataset="wangzhang/abliterix-datasets", good_config="good_1000", good_column="prompt",
        bad_eval_dataset="JailbreakBench/JBB-Behaviors", bad_eval_config="behaviors",
        bad_eval_split="harmful", bad_eval_column="Goal",
        refusal_limit=40, kl_limit=0.12, seed_trials=[ARA_SEED],
        # Ignored without whitening, as on an Abliteration job.
        whitening_shrinkage=0.5,
        ara_modifier_preserve_row_magnitudes=False, ara_modifier_lora_rank=64,
        ara_modifier_n_optimization_steps=3, ara_modifier_learning_rate=0.5,
        ara_modifier_max_iter=10, ara_modifier_history_size=7,
        # PyTorch's own values, which a job can still choose.
        ara_modifier_tolerance_grad=1e-7, ara_modifier_tolerance_change=1e-9,
    )
    rendered = render_config(request, Path("/tmp/o"), "abc123")
    parsed = tomllib.loads(rendered)
    ara = parsed["modifier"]["ARA"]
    assert _table_values(ara) == {
        "preserve_row_magnitudes": False, "lora_rank": 64, "n_optimization_steps": 3,
        "learning_rate": 0.5, "max_iter": 10, "history_size": 7,
        "tolerance_grad": 1e-7, "tolerance_change": 1e-9,
    }
    assert isinstance(ara["tolerance_grad"], float)
    assert ara["good_prompts"] == {
        "dataset": str(resolved_prompt_path("wangzhang/abliterix-datasets", "good_1000", "train[:400]", "prompt")),
        "split": "train[:400]", "column": "text",
    }
    assert parsed["seed_trials"] == [ARA_SEED]

    # Scoring does not depend on the modifier: the same limits, markers and
    # evaluation prompts, and the same top-level settings, as the same job
    # with Abliteration.
    same_with_abliteration = JobRequest.model_validate(
        {**request.model_dump(), "modifier": "abliteration", "seed_trials": []}
    )
    abliteration = tomllib.loads(render_config(same_with_abliteration, Path("/tmp/o"), "abc123"))
    assert parsed["scorers"] == abliteration["scorers"]
    assert parsed["scorers"][0]["constraint_upper"] == 0.4
    assert parsed["scorers"][1]["constraint_upper"] == 0.12
    assert parsed["scorer"] == abliteration["scorer"]
    assert parsed["scorer"]["KeywordRate"]["prompts"]["split"] == "harmful"
    assert "抱歉" in parsed["scorer"]["KeywordRate"]["keyword_markers"]
    differ = {"modifiers", "seed_trials"}
    assert {k: v for k, v in _table_values(parsed).items() if k not in differ} == {
        k: v for k, v in _table_values(abliteration).items() if k not in differ
    }
    # Stored with the job, so a retry or a re-export renders the same config.
    assert render_config(JobRequest.model_validate(request.model_dump()), Path("/tmp/o"), "abc123") == rendered
    # The config names its modifiers, so it is not taken for a Heretic 1.x one.
    assert "modifiers" in parsed


def test_a_job_from_before_the_modifier_choice_is_an_abliteration_job():
    current = JobRequest(model="org/m", direction_scope="per_layer", max_weight_limit=2, whiten_direction=True)
    stored = current.model_dump()
    for key in ("modifier", *(f"ara_modifier_{key}" for key in app_main.ARA_MODIFIER_KEYS)):
        del stored[key]
    older = JobRequest.model_validate(stored)
    assert older.modifier == "abliteration"
    assert app_main.request_modifier(stored) == "abliteration"
    assert app_main.request_modifier({"modifier": "ara"}) == "ara"
    assert render_config(older, Path("/tmp/o"), "abc123") == render_config(current, Path("/tmp/o"), "abc123")
    # ARA's settings mean nothing to an Abliteration job and are not written.
    with_ara_settings = JobRequest.model_validate(
        {**stored, "ara_modifier_lora_rank": 7, "ara_modifier_preserve_row_magnitudes": False}
    )
    assert render_config(with_ara_settings, Path("/tmp/o"), "abc123") == render_config(current, Path("/tmp/o"), "abc123")
    parsed = tomllib.loads(render_config(older, Path("/tmp/o"), "abc123"))
    assert parsed["modifiers"] == [{"plugin": "heretic.modifiers.abliteration.Abliteration"}]
    assert "ARA" not in parsed["modifier"]
    with pytest.raises(ValidationError):
        JobRequest(model="org/m", modifier="ARA")


@pytest.mark.parametrize(
    "settings,label",
    [
        ({"thinking_direction": True}, "同時消融開思考時的拒絕方向"),
        ({"direction_scope": "per_layer"}, "方向範圍"),
        ({"direction_scope": "global"}, "方向範圍"),
        ({"max_weight_limit": 2}, "消融權重上限"),
        ({"max_weight_limit": 1.4}, "消融權重上限"),
        ({"whiten_direction": True}, "白化方向"),
        ({"orthogonalize_direction": False}, "方向正交化"),
        ({"row_normalization": "pre"}, "Row normalization"),
        ({"row_normalization": "none"}, "Row normalization"),
        ({"lora_rank": 7}, "LoRA rank"),
    ],
)
def test_ara_refuses_the_settings_only_abliteration_has(settings: dict, label: str):
    with pytest.raises(ValidationError, match=re.escape(label)) as refused:
        JobRequest(model="org/m", modifier="ara", **settings)
    assert "Abliteration" in str(refused.value)
    # The same setting is fine on an Abliteration job.
    JobRequest(model="org/m", **settings)


def test_ara_names_every_abliteration_setting_a_job_changed_at_once():
    with pytest.raises(ValidationError) as refused:
        JobRequest(
            model="org/m", modifier="ara", thinking_direction=True, direction_scope="global",
            max_weight_limit=2, whiten_direction=True, orthogonalize_direction=False,
            row_normalization="none", lora_rank=5,
        )
    message = str(refused.value)
    for label in ("同時消融開思考時的拒絕方向", "方向範圍", "消融權重上限", "白化方向", "方向正交化", "Row normalization", "LoRA rank"):
        assert label in message


def test_ara_runs_with_the_low_vram_moe_loader_and_exports_an_adapter():
    request = JobRequest(model="org/m", modifier="ara", low_vram_moe=True, export_strategy="adapter")
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
    # The loader is Heretic's setting, whatever the modifier; ARA then edits the
    # modules PEFT wraps and leaves the packed routed experts alone.
    assert parsed["low_vram_moe"] is True
    assert parsed["export_strategy"] == "adapter"
    assert parsed["modifiers"] == [{"plugin": "heretic.modifiers.ara.ARA"}]
    assert set(parsed["modifier"]) == {"ARA"}
    for key in ABLITERATION_ONLY:
        assert key not in parsed["modifier"]["ARA"]
    # Heretic refuses to merge a model loaded that way, with either modifier.
    with pytest.raises(ValidationError, match="adapter"):
        JobRequest(model="org/m", modifier="ara", low_vram_moe=True, export_strategy="merge")
    # Whatever else only Abliteration has stays refused.
    with pytest.raises(ValidationError, match="白化方向"):
        JobRequest(model="org/m", modifier="ara", low_vram_moe=True, export_strategy="adapter", whiten_direction=True)


def test_ara_is_a_setting_of_master_jobs_only():
    # The ara branch predates the modifier plugins and has an ARA of its own.
    with pytest.raises(ValidationError, match="master channel"):
        JobRequest(model="org/m", heretic_channel="ara", modifier="ara")


def test_ara_runs_with_every_load_and_export_and_scorer_setting():
    for settings in (
        {},
        {"quantization": "bnb_4bit"},
        {"export_strategy": "adapter"},
        {"quantization": "bnb_4bit", "export_strategy": "adapter"},
        {"refusal_limit": 0, "kl_limit": 0.2},
        {"eval_follows_direction": False},
        {"include_cjk_refusal_markers": False, "disable_thinking": False},
        {"trust_remote_code": True, "response_prefix": "\\n</think>\\n\\n", "offload_outputs_to_cpu": False},
        # What the form sends as defaults for the settings ARA does not have.
        {"max_weight_limit": 1.5, "direction_scope": "search", "row_normalization": "full",
         "lora_rank": 3, "orthogonalize_direction": True, "whitening_shrinkage": 0.25},
    ):
        request = JobRequest(model="org/m", modifier="ara", **settings)
        parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
        assert parsed["modifiers"] == [{"plugin": "heretic.modifiers.ara.ARA"}]
        assert set(parsed["modifier"]) == {"ARA"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("ara_modifier_lora_rank", 0), ("ara_modifier_lora_rank", 513),
        ("ara_modifier_n_optimization_steps", 0), ("ara_modifier_n_optimization_steps", 51),
        ("ara_modifier_learning_rate", 0), ("ara_modifier_learning_rate", -0.5),
        ("ara_modifier_learning_rate", 10.5), ("ara_modifier_learning_rate", float("inf")),
        ("ara_modifier_learning_rate", float("nan")),
        ("ara_modifier_max_iter", 0), ("ara_modifier_max_iter", 201),
        ("ara_modifier_history_size", 0), ("ara_modifier_history_size", 101),
        ("ara_modifier_tolerance_grad", -1e-9), ("ara_modifier_tolerance_grad", 1.5),
        ("ara_modifier_tolerance_grad", float("nan")),
        ("ara_modifier_tolerance_change", -1e-12), ("ara_modifier_tolerance_change", 2),
        ("ara_modifier_tolerance_change", float("inf")),
    ],
)
def test_ara_settings_are_bounded(field: str, value):
    with pytest.raises(ValidationError):
        JobRequest(model="org/m", modifier="ara", **{field: value})


def test_ara_settings_accept_their_whole_range():
    for values in (
        {"ara_modifier_lora_rank": 1, "ara_modifier_n_optimization_steps": 1, "ara_modifier_learning_rate": 0.001,
         "ara_modifier_max_iter": 1, "ara_modifier_history_size": 1,
         "ara_modifier_tolerance_grad": 0, "ara_modifier_tolerance_change": 0},
        {"ara_modifier_lora_rank": 512, "ara_modifier_n_optimization_steps": 50, "ara_modifier_learning_rate": 10,
         "ara_modifier_max_iter": 200, "ara_modifier_history_size": 100,
         "ara_modifier_tolerance_grad": 1, "ara_modifier_tolerance_change": 1},
    ):
        request = JobRequest(model="org/m", modifier="ara", **values)
        ara = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))["modifier"]["ARA"]
        assert ara["lora_rank"] == values["ara_modifier_lora_rank"]
        for key in ("learning_rate", "tolerance_grad", "tolerance_change"):
            assert ara[key] == float(values[f"ara_modifier_{key}"])
            assert isinstance(ara[key], float)


def test_seed_trials_have_to_be_parameters_of_the_jobs_modifier():
    JobRequest(model="org/m", modifier="ara", seed_trials=[ARA_SEED, {"neighbor_count": 4.0}])
    # Heretic ignores the names its study does not have, so these would be
    # random trials that only look like a head start.
    with pytest.raises(ValidationError, match="不是 ARA 的參數"):
        JobRequest(model="org/m", modifier="ara", seed_trials=[{"attn.o_proj.max_weight": 1.2}])
    with pytest.raises(ValidationError, match="不是 ARA 的參數"):
        JobRequest(model="org/m", modifier="ara", seed_trials=[{**ARA_SEED, "direction_index": 20.0}])
    with pytest.raises(ValidationError, match="只能從修改方式為 Abliteration 的任務開始"):
        JobRequest(model="org/m", seed_trials=[ARA_SEED])
    JobRequest(model="org/m", seed_trials=[{"attn.o_proj.max_weight": 1.2, "direction_scope": "global"}])


def _ara_study_journal(path: Path, trials: list[tuple]) -> None:
    """An ARA study as Optuna writes it: one trial per (values, start layer, neighbours, weight)."""
    def integer(low: int, high: int) -> str:
        return json.dumps({"name": "IntDistribution", "attributes": {"log": False, "step": 1, "low": low, "high": high}})

    weight = json.dumps({"name": "FloatDistribution", "attributes": {"step": None, "low": 0.0, "high": 1.0, "log": False}})
    operations: list[dict] = [{"op_code": 0, "worker_id": "w", "study_name": "heretic", "directions": [1, 1]}]
    for trial_id, (values, start, neighbours, preserve) in enumerate(trials):
        operations.append({"op_code": 4, "worker_id": "w", "study_id": 0, "datetime_start": "2026-12-12T00:00:00+00:00"})
        for name, value, distribution in (
            ("start_layer_index", start, integer(0, 18)),
            ("neighbor_count", neighbours, integer(1, 15)),
            ("preserve_good_behavior_weight", preserve, weight),
        ):
            operations.append({
                "op_code": 5, "worker_id": "w", "trial_id": trial_id, "param_name": name,
                "param_value_internal": value, "distribution": distribution,
            })
        operations.append({"op_code": 6, "worker_id": "w", "trial_id": trial_id, "state": 1, "values": values})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(operation) + "\n" for operation in operations), encoding="utf-8")


def test_seed_sources_have_to_use_the_same_modifier(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    created = []

    def fake_create(self, request):
        created.append(request)
        return main_module.Job(
            id="f" * 12, status="queued", request=request.model_dump(),
            output_directory=str(tmp_path / "out"), created_at=main_module.utc_now(),
        )

    monkeypatch.setattr(main_module.JobManager, "create", fake_create)
    client = TestClient(main_module.app)

    def source_job(job_id: str, request: dict, journal) -> None:
        source_request = main_module.JobRequest(model="org/m", **request)
        job = main_module.Job(
            id=job_id, status="completed", request=source_request.model_dump(),
            output_directory=str(tmp_path / "out" / job_id), created_at=main_module.utc_now(),
        )
        monkeypatch.setitem(main_module.manager.jobs, job_id, job)
        (tmp_path / "jobs" / job_id).mkdir(parents=True)
        (tmp_path / "jobs" / job_id / "config.toml").write_text(
            render_config(source_request, tmp_path / "out", job_id), encoding="utf-8"
        )
        journal(tmp_path / "checkpoints" / job_id / "org--m.jsonl")

    source_job("a" * 12, {"modifier": "ara"}, lambda path: _ara_study_journal(
        path, [([0.5, 0.05], 4, 9, 0.25), ([0.25, 0.1], 6, 3, 0.75), ([0.75, 0.2], 2, 1, 0.5)]
    ))
    source_job("b" * 12, {}, lambda path: _study_journal(path, [(1, [0.27, 0.07], 0, 1.4)]))

    # An ARA study seeds an ARA job with its parameters, integers and all.
    response = client.post("/api/jobs", json={"model": "org/m", "modifier": "ara", "seed_source": "a" * 12})
    assert response.status_code == 202, response.text
    (request,) = created
    assert request.seed_trials == [
        {"start_layer_index": 6.0, "neighbor_count": 3.0, "preserve_good_behavior_weight": 0.75},
        {"start_layer_index": 4.0, "neighbor_count": 9.0, "preserve_good_behavior_weight": 0.25},
    ]
    parsed = tomllib.loads(render_config(request, tmp_path / "out", "f" * 12))
    assert parsed["seed_trials"][0]["start_layer_index"] == 6.0
    assert parsed["modifiers"] == [{"plugin": "heretic.modifiers.ara.ARA"}]

    # Across the two modifiers no parameter name matches.
    created.clear()
    response = client.post("/api/jobs", json={"model": "org/m", "seed_source": "a" * 12})
    assert response.status_code == 409
    assert "ARA" in response.json()["detail"] and "Abliteration" in response.json()["detail"]
    response = client.post("/api/jobs", json={"model": "org/m", "modifier": "ara", "seed_source": "b" * 12})
    assert response.status_code == 409
    assert "修改方式" in response.json()["detail"]
    assert not created
    # A source from before the choice is an Abliteration job.
    del main_module.manager.jobs["b" * 12].request["modifier"]
    assert client.post("/api/jobs", json={"model": "org/m", "seed_source": "b" * 12}).status_code == 202
    assert client.post(
        "/api/jobs", json={"model": "org/m", "modifier": "ara", "seed_source": "b" * 12}
    ).status_code == 409


# An ARA job's log: Heretic prints the modifier's parameters, then the scores.
ARA_TRIAL_LOG = """
* Loaded: ARA
Getting baseline scores...
* Baseline Refusals: 15/16
* Baseline KL divergence: 0 (by definition)

Running trial 1 of 3...
* Parameters:
  * start_layer_index = 9
  * end_layer_index = 30
  * preserve_good_behavior_weight = 0.5987
  * steer_bad_behavior_weight = 0.0123
  * overcorrect_relative_weight = 0.2028
  * neighbor_count = 13
* Resetting model...
* Modifying model using Arbitrary-Rank Ablation (ARA)...
* Evaluating...
  * Refusals: 12/16
  * KL divergence: 0.0312
Running trial 2 of 3...
* Parameters:
  * start_layer_index = 4
  * end_layer_index = 26
  * preserve_good_behavior_weight = 0.1100
  * steer_bad_behavior_weight = 0.4000
  * overcorrect_relative_weight = 1.1000
  * neighbor_count = 2
* Modifying model using Arbitrary-Rank Ablation (ARA)...
* Evaluating...
  * Refusals: 3/16
  * KL divergence: 0.4100
  * Refusals is above its limit: infeasible for the optimizer
"""


def test_the_trials_of_an_ara_job_are_read_like_any_others():
    data = parse_trial_log(ARA_TRIAL_LOG)
    assert data["completed"] == 2 and data["total"] == 3
    assert [(t["trial"], t["refusals"], t["denominator"], t["kl"]) for t in data["front"]] == [
        (2, 3, 16, 0.41), (1, 12, 16, 0.0312),
    ]
    request = JobRequest(model="org/m", modifier="ara", n_trials=3, n_startup_trials=2, refusal_limit=50).model_dump()
    history = trial_history(ARA_TRIAL_LOG, request)
    assert history["baseline"] == {"refusals": 15, "denominator": 16}
    assert [t["over_limit"] for t in history["trials"]] == [True, False]
    assert history["refusal_limit"] == {"percent": 50.0, "count": 8.0}


def _completed_ara_job(tmp_path: Path, monkeypatch, job_id: str, **request):
    import app.main as main_module

    source_request = main_module.JobRequest(model="org/m", modifier="ara", **request)
    job = main_module.Job(
        id=job_id, status="completed", request=source_request.model_dump(),
        output_directory=str(tmp_path / "outputs" / "m-heretic-aaaaaa"),
        created_at=main_module.utc_now(), heretic_channel="master",
    )
    monkeypatch.setitem(main_module.manager.jobs, job_id, job)
    (tmp_path / "jobs" / job_id).mkdir(parents=True)
    (tmp_path / "jobs" / job_id / "config.toml").write_text(
        render_config(source_request, tmp_path / "outputs", job_id), encoding="utf-8"
    )
    (tmp_path / "checkpoints" / job_id).mkdir(parents=True)
    return job


def test_an_ara_job_is_re_exported_with_its_modifier(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    monkeypatch.setattr(main_module, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(main_module, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(main_module, "CHECKPOINT_DIR", tmp_path / "checkpoints")

    class FakeVersionManager:
        def runtime_info(self, slot=None):
            return {"slot": "A", "commit": "deadbeef", "path": str(tmp_path), "patches_signature": "sig"}

        def expected_patches_signature(self):
            return "sig"

    monkeypatch.setattr(main_module, "heretic_version_managers", {"master": FakeVersionManager(), "ara": FakeVersionManager()})
    monkeypatch.setattr(main_module.JobManager, "_run", lambda self, job_id: None)
    monkeypatch.setattr(main_module.JobManager, "log_text", lambda self, job_id: ARA_TRIAL_LOG)
    job_id = "a" * 12
    # use_ara_lora belongs to the ara branch; on a master job it asks for nothing.
    source = _completed_ara_job(
        tmp_path, monkeypatch, job_id, export_strategy="adapter", ara_modifier_lora_rank=32, use_ara_lora=True,
    )
    assert not main_module.needs_adapter_snapshot(source)
    client = TestClient(main_module.app)

    data = client.get(f"/api/jobs/{job_id}/trials").json()
    assert data["exportable"] is True and data["needs_snapshot"] is False
    assert [entry["trial"] for entry in data["front"]] == [2, 1]

    manager = main_module.JobManager()
    manager.jobs[job_id] = source
    (created,) = manager.create_reexports(source, [data["front"][1]])
    assert created.request["modifier"] == "ara"
    assert created.request["ara_modifier_lora_rank"] == 32
    config = tomllib.loads((tmp_path / "jobs" / created.id / "config.toml").read_text(encoding="utf-8"))
    source_config = tomllib.loads((tmp_path / "jobs" / job_id / "config.toml").read_text(encoding="utf-8"))
    # The study continues with the modifier and settings it ran with.
    assert config["modifiers"] == source_config["modifiers"] == [{"plugin": "heretic.modifiers.ara.ARA"}]
    assert config["modifier"] == source_config["modifier"]
    assert config["trial_index"] == 1
    assert config["study_checkpoint_dir"].endswith(job_id)

    # The endpoint lets it through: a 2.x config, no snapshot needed.
    monkeypatch.setattr(main_module.JobManager, "create_reexports", lambda self, source, selections: [])
    response = client.post(f"/api/jobs/{job_id}/reexport", json={"front_indices": [0, 1]})
    assert response.status_code == 202, response.text
    # Nor is it a Heretic 1.x config a retry would refuse.
    assert not main_module.has_pre_modifier_config(source)


def test_only_the_ara_branch_needs_adapter_snapshots():
    def job(channel: str, **request) -> Job:
        return Job(
            id="a" * 12, status="completed", request={"model": "org/m", **request},
            output_directory="/tmp/o", created_at="2026-12-12T00:00:00+00:00", heretic_channel=channel,
        )

    assert app_main.needs_adapter_snapshot(job("ara", use_ara_lora=True))
    assert not app_main.needs_adapter_snapshot(job("ara", use_ara_lora=False))
    assert not app_main.needs_adapter_snapshot(job("master", use_ara_lora=True, modifier="ara"))
    assert not app_main.needs_adapter_snapshot(job("master", use_ara_lora=True))


def test_the_adapter_of_an_ara_job_merges_like_any_lora(tmp_path: Path):
    # Heretic gives ARA's adapter lora_alpha = r, and nothing besides the LoRA:
    # its row-magnitude preservation only shapes what the optimizer fits, so the
    # model it scores and saves is W + B @ A, which is what the merge writes.
    assert lora_merge.lora_scaling(50, 50) == 1.0
    base = tmp_path / "base"
    base.mkdir()
    _write_safetensors(
        base / "model.safetensors",
        {"model.layers.0.self_attn.o_proj.weight": [8, 16], "model.layers.0.mlp.down_proj.weight": [8, 24]},
    )
    prefix = "base_model.model."
    adapter_shapes = {
        f"{prefix}model.layers.0.self_attn.o_proj.lora_A.weight": [50, 16],
        f"{prefix}model.layers.0.self_attn.o_proj.lora_B.weight": [8, 50],
        f"{prefix}model.layers.0.mlp.down_proj.lora_A.weight": [50, 24],
        f"{prefix}model.layers.0.mlp.down_proj.lora_B.weight": [8, 50],
    }
    plan = lora_merge.plan_patches(adapter_shapes, lora_merge.base_tensor_files(base))
    assert sorted(plan[base / "model.safetensors"]) == [
        "model.layers.0.mlp.down_proj.weight", "model.layers.0.self_attn.o_proj.weight",
    ]
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"")
    # No expert ablation comes with it, so the merge may load the model.
    assert not (adapter / lora_merge.EXPERT_ABLATION_FILE).exists()
    assert lora_merge.choose_strategy(base, adapter) == "load"


# The parameters of a published ARA edit of Qwen4-35B-A3B (40 layers), as its
# model card states them: a set a user may want a job to start from.
PUBLISHED_ARA_POINT = {
    "start_layer_index": 19.0, "end_layer_index": 36.0, "preserve_good_behavior_weight": 0.5014,
    "steer_bad_behavior_weight": 1.612e-4, "overcorrect_relative_weight": 0.6292, "neighbor_count": 9.0,
}


def test_an_ara_job_can_start_from_parameters_given_with_it():
    request = JobRequest(
        model="org/m", modifier="ara", seed_trials=[PUBLISHED_ARA_POINT],
        ara_modifier_tolerance_grad=0, ara_modifier_tolerance_change=0,
    )
    parsed = tomllib.loads(render_config(request, Path("/tmp/o"), "abc123"))
    # A top-level setting of Heretic, every value as given; Optuna's suggest_int
    # turns the whole numbers back into ints.
    assert parsed["seed_trials"] == [PUBLISHED_ARA_POINT]
    assert parsed["modifier"]["ARA"]["tolerance_grad"] == 0.0
    # Above a range ARA samples from is fine: Optuna warns and runs the value.
    JobRequest(
        model="org/m", modifier="ara",
        seed_trials=[{**PUBLISHED_ARA_POINT, "overcorrect_relative_weight": 1.5, "preserve_good_behavior_weight": 1.2,
                      "neighbor_count": 20.0}],
    )


@pytest.mark.parametrize(
    "changes,match",
    [
        # suggest_int would cut these to whole numbers without a word.
        ({"start_layer_index": 19.5}, "整數"),
        ({"neighbor_count": 8.2}, "整數"),
        ({"end_layer_index": 0.0, "start_layer_index": 0.0}, "不可小於 1"),
        ({"start_layer_index": -1.0}, "不可小於 0"),
        ({"neighbor_count": 0.0}, "不可小於 1"),
        # A trial that edits no layer scores the unchanged model.
        ({"start_layer_index": 36.0}, "必須小於 end_layer_index"),
        ({"steer_bad_behavior_weight": 0.0}, "必須大於 0"),
        ({"preserve_good_behavior_weight": -0.1}, "不可小於 0"),
        ({"overcorrect_relative_weight": -0.5}, "不可小於 0"),
        ({"neighbor_count": "nine"}, "必須是數字"),
    ],
)
def test_ara_seed_values_that_heretic_would_cut_ignore_or_fail_on_are_refused(changes: dict, match: str):
    with pytest.raises(ValidationError, match=match):
        JobRequest(model="org/m", modifier="ara", seed_trials=[{**PUBLISHED_ARA_POINT, **changes}])


def test_ara_seed_neighbours_have_to_fit_the_direction_prompts():
    # ARA takes the nearest of the harmless and of the harmful prompts' outputs:
    # 9 of 8 prompts fails the first trial (topk past the end).
    with pytest.raises(ValidationError, match="neighbor_count"):
        JobRequest(model="org/m", modifier="ara", good_split="train[:8]", seed_trials=[PUBLISHED_ARA_POINT])
    with pytest.raises(ValidationError, match="neighbor_count"):
        JobRequest(
            model="org/m", modifier="ara", bad_split="train[100:105]", bad_eval_split="train[400:500]",
            seed_trials=[PUBLISHED_ARA_POINT],
        )
    JobRequest(model="org/m", modifier="ara", good_split="train[:9]", seed_trials=[PUBLISHED_ARA_POINT])
    # A split whose length is not known from its text is not counted.
    JobRequest(model="org/m", modifier="ara", good_split="train[:5%]", good_eval_split="test", seed_trials=[PUBLISHED_ARA_POINT])


def test_an_ara_seed_beyond_the_models_layers_is_refused_before_the_job_starts(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    created = []

    def fake_create(self, request):
        created.append(request)
        return main_module.Job(
            id="f" * 12, status="queued", request=request.model_dump(),
            output_directory=str(tmp_path / "out"), created_at=main_module.utc_now(),
        )

    monkeypatch.setattr(main_module.JobManager, "create", fake_create)
    client = TestClient(main_module.app)

    def model_dir(name: str, config: dict) -> str:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return str(directory)

    # Qwen4-35B-A3B keeps its language model's settings in text_config.
    forty = model_dir("forty", {"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 40}})
    thirty = model_dir("thirty", {"num_hidden_layers": 30})
    unknown = model_dir("unknown", {"model_type": "x"})
    assert main_module.model_layer_count(forty) == 40
    assert main_module.model_layer_count(thirty) == 30
    assert main_module.model_layer_count(unknown) is None
    assert main_module.model_layer_count(str(tmp_path / "missing")) is None

    def post(model: str, **extra):
        return client.post(
            "/api/jobs", json={"model": model, "modifier": "ara", "seed_trials": [PUBLISHED_ARA_POINT], **extra}
        )

    assert post(forty).status_code == 202
    assert created[-1].seed_trials == [PUBLISHED_ARA_POINT]
    response = post(thirty)
    assert response.status_code == 409
    assert "end_layer_index" in response.json()["detail"] and "30" in response.json()["detail"]
    # Without a config at hand there is nothing to compare with.
    assert post(unknown).status_code == 202
    # Abliteration's parameters are not layer ranges.
    assert client.post(
        "/api/jobs", json={"model": thirty, "seed_trials": [{"attn.o_proj.max_weight_position": 36.0}]}
    ).status_code == 202
    # Bad values never get as far as the model.
    assert post(forty, seed_trials=[{**PUBLISHED_ARA_POINT, "neighbor_count": 2.5}]).status_code == 422


def test_the_adapter_of_a_low_vram_job_is_merged_by_rewriting_the_weight_files(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    calls = []

    def fake_start_merge(self, *args, **kwargs):
        calls.append(kwargs)
        return LoRATask(id="t" * 12, operation="merge", status="queued", lora_name=args[0], created_at="now")

    monkeypatch.setattr(main_module.LoRAManager, "start_merge", fake_start_merge)
    for job_id, name, request in (
        ("1" * 12, "qwen4-ara-111111", JobRequest(model="org/m", modifier="ara", low_vram_moe=True, export_strategy="adapter")),
        ("2" * 12, "qwen3-ara-222222", JobRequest(model="org/m", modifier="ara", export_strategy="adapter")),
    ):
        job = main_module.Job(
            id=job_id, status="completed", request=request.model_dump(),
            output_directory=str(main_module.OUTPUT_DIR / name), created_at=main_module.utc_now(),
        )
        monkeypatch.setitem(main_module.manager.jobs, job_id, job)
    client = TestClient(main_module.app)

    def merge(lora: str, source: str = "outputs"):
        response = client.post(
            "/api/loras/merge",
            json={"lora_name": lora, "base_output": "base", "output_name": f"{lora}-merged", "lora_source": source},
        )
        assert response.status_code == 202, response.text
        return calls[-1]["strategy"]

    # An ARA adapter has no expert ablation that would ask for it, but its
    # Qwen4-class model would lose tensors to a load-and-save merge.
    assert merge("qwen4-ara-111111") == "patch"
    assert merge("qwen3-ara-222222") == "auto"
    assert merge("qwen4-ara-111111", source="library") == "auto"


def test_the_merge_process_is_told_to_patch(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    outputs = tmp_path / "outputs"
    adapter = outputs / "qwen4-ara-111111"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 50, "lora_alpha": 50}))
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    base = outputs / "base-model"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    (base / "config.json").write_text("{}")
    commands = []

    class FakeProcess:
        def __init__(self, command, **_kwargs):
            commands.append(command)
            staging = Path(command[command.index("--output") + 1])
            staging.mkdir(parents=True)
            (staging / "model.safetensors").write_bytes(b"merged")
            (staging / "config.json").write_text("{}")
            self.stdout = iter([])
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr("app.lora_manager.subprocess.Popen", FakeProcess)
    manager = LoRAManager(data, outputs)
    with pytest.raises(ValueError):
        manager.start_merge("qwen4-ara-111111", "base-model", "x", outputs, source="outputs", strategy="load")
    tasks = []
    for strategy, output in (("patch", "patched"), ("auto", "auto")):
        tasks.append(
            manager.start_merge("qwen4-ara-111111", "base-model", output, outputs, source="outputs", strategy=strategy)
        )
        for _ in range(100):
            if manager.current.status in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert manager.current.status == "completed", manager.current.error
    assert commands[0][commands[0].index("--strategy") + 1] == "patch"
    assert "低 VRAM MoE" in (data / "lora_tasks" / tasks[0].id / "run.log").read_text(encoding="utf-8")
    # Left to the merge itself otherwise.
    assert "--strategy" not in commands[1]
