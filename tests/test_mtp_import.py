"""Bringing a model's original MTP head (Qwen4's draft tensors) into an Ollama import.

Every model here is a hand-written Safetensors file (8-byte little-endian
header length, JSON header, data); nothing touches the network or a real model.
"""

import hashlib
import json
import re
import shutil
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ollama_import import (
    MTP_DRAFT_PARAMETER,
    MTP_FORMAT_ERROR,
    MTP_WEIGHT_FILE,
    MtpUnavailable,
    OllamaImport,
    OllamaImportManager,
    conversion_extra_args,
    directory_mtp_tensors,
    gguf_artifact_paths,
    is_mtp_tensor_name,
    model_card_base,
    mtp_base_location,
    mtp_config_mismatch,
    mtp_modelfile_options,
    mtp_scope_error,
    parse_modelfile,
    read_safetensors_header,
    recorded_merge_base,
    write_mtp_safetensors,
)

QWEN4 = "Qwen4MoeForConditionalGeneration"


def qwen4_config(**text_overrides) -> dict:
    text = {
        "hidden_size": 8, "vocab_size": 16, "num_hidden_layers": 2, "mtp_num_hidden_layers": 1,
        "mtp": {"num_hidden_layers": 1, "layer_types": ["full_attention"]},
        "num_experts": 4, "moe_intermediate_size": 4,
    }
    text.update(text_overrides)
    return {"architectures": [QWEN4], "model_type": "qwen4_moe", "text_config": text}


def blob(label: str, size: int) -> bytes:
    """Deterministic bytes that differ per label."""
    out = b""
    counter = 0
    while len(out) < size:
        out += hashlib.sha256(f"{label}:{counter}".encode()).digest()
        counter += 1
    return out[:size]


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict = {"__metadata__": {"format": "pt"}}
    data = b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


MAIN_TENSORS = {
    "model.language_model.embed_tokens.weight": ("BF16", [16, 8], 256),
    "model.language_model.layers.0.self_attn.q_proj.weight": ("BF16", [8, 8], 128),
    "model.language_model.layers.1.mlp.experts.down_proj": ("BF16", [4, 8, 4], 256),
    "lm_head.weight": ("BF16", [16, 8], 256),
}
MTP_TENSORS = {
    "mtp.fc_embedding.weight": ("BF16", [8, 8], 128),
    "mtp.pre_fc_norm_hidden.weight": ("BF16", [8], 16),
    "mtp.layers.0.self_attn.q_proj.weight": ("BF16", [8, 8], 128),
    "mtp.layers.0.mlp.experts.gate_up_proj": ("F32", [4, 8, 8], 1024),
}


def make_model(
    directory: Path, *, mtp: bool, label: str = "base", config: dict | None = None,
    sharded: bool = True, card: str | None = None,
) -> Path:
    """A Qwen4-like model directory; with mtp, the head shares the last shard with main tensors."""
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(json.dumps(config or qwen4_config()))
    (directory / "tokenizer-compat").mkdir()
    (directory / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    if card is not None:
        (directory / "README.md").write_text(card)
    entries = {name: (dtype, shape, blob(f"{label}:{name}", size)) for name, (dtype, shape, size) in MAIN_TENSORS.items()}
    head = {name: (dtype, shape, blob(f"head:{label}:{name}", size)) for name, (dtype, shape, size) in MTP_TENSORS.items()}
    names = list(entries)
    if not sharded:
        write_safetensors(directory / "model.safetensors", {**entries, **(head if mtp else {})})
        return directory
    first = {name: entries[name] for name in names[:2]}
    # The head sits together with main-model tensors, as in Qwen4's last shards.
    last = {**{name: entries[name] for name in names[2:]}, **(head if mtp else {})}
    write_safetensors(directory / "model-00001-of-00002.safetensors", first)
    write_safetensors(directory / "model-00002-of-00002.safetensors", last)
    weight_map = {name: "model-00001-of-00002.safetensors" for name in first}
    weight_map.update({name: "model-00002-of-00002.safetensors" for name in last})
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": weight_map})
    )
    return directory


def tensor_bytes(path: Path) -> dict[str, tuple[str, list[int], bytes]]:
    start, header = read_safetensors_header(path)
    raw = path.read_bytes()
    return {
        name: (entry["dtype"], entry["shape"], raw[start + entry["data_offsets"][0]:start + entry["data_offsets"][1]])
        for name, entry in header.items()
    }


def tree_digest(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def record_merge(data_dir: Path, output_name: str, base: str, finished_at: str = "2026-12-01T00:00:00+00:00",
                 task_id: str = "task1") -> None:
    path = data_dir / "lora_tasks" / task_id / "task.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "id": task_id, "operation": "merge", "status": "completed", "output_name": output_name,
        "base_model": base, "finished_at": finished_at,
    }))


# A converter that records what it was given instead of converting.
FAKE_CONVERTER = """
import json, shutil, sys
from pathlib import Path
source = Path(sys.argv[1])
out = Path(sys.argv[sys.argv.index("--outfile") + 1])
report_dir = Path({report!r})
report_dir.mkdir(exist_ok=True)
report = {{"argv": sys.argv[1:], "source": str(source), "files": sorted(p.name for p in source.iterdir())}}
index = source / "model.safetensors.index.json"
if index.is_file():
    report["weight_map"] = json.loads(index.read_text())["weight_map"]
for path in source.glob("model-mtp*.safetensors"):
    shutil.copy(path, report_dir / path.name)
(report_dir / "report.json").write_text(json.dumps(report))
out.write_bytes(b"bf16-gguf")
"""


@pytest.fixture
def no_hub(monkeypatch):
    """No Hugging Face access at all: nothing is cached, nothing can be fetched."""
    calls = []

    def download(repo_id, filename, **kwargs):
        calls.append((repo_id, filename, kwargs.get("local_files_only", False)))
        raise FileNotFoundError(f"{repo_id}/{filename} is not cached")

    monkeypatch.setattr("app.ollama_import.hf_hub_download", download)
    return calls


@pytest.fixture
def tools(tmp_path: Path, monkeypatch):
    llama = tmp_path / "llama.cpp"
    llama.mkdir()
    report = tmp_path / "report"
    (llama / "convert_hf_to_gguf.py").write_text(FAKE_CONVERTER.format(report=str(report)))
    quantizer = llama / "build" / "bin" / "llama-quantize"
    quantizer.parent.mkdir(parents=True)
    quantizer.write_text(f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\nPath(sys.argv[2]).write_bytes(b'quantized')\n")
    quantizer.chmod(0o755)
    monkeypatch.setattr("app.ollama_import.LLAMA_CPP_DIR", llama)
    return report


def new_item(output_name: str, include_mtp: bool, quantize: str | None = None, modelfile: str = "FROM .") -> OllamaImport:
    return OllamaImport(
        id="mtp-test", status="running", output_name=output_name, model_name="m:latest",
        base_url="http://ollama:11434", quantize=quantize, created_at="2026-12-11T00:00:00+00:00",
        modelfile=modelfile, resolved_format="gguf", include_mtp=include_mtp,
    )


def run_conversion(manager: OllamaImportManager, item: OllamaImport) -> Path:
    manager.current = item
    manager._persist(item)
    return manager._ensure_gguf(item, manager.output_dir / item.output_name, "0.40.21")


# --- off: today's behaviour ---------------------------------------------------------


def test_without_the_option_args_names_and_modelfile_are_unchanged(tmp_path: Path):
    source = make_model(tmp_path / "out", mtp=True)
    assert conversion_extra_args(source) == ["--no-mtp"]
    assert conversion_extra_args(source, include_mtp=False) == ["--no-mtp"]
    assert conversion_extra_args(source, include_mtp=True) == []
    (source / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    assert conversion_extra_args(source, include_mtp=True) == []

    bf16, final = gguf_artifact_paths(tmp_path, "out", "q4_K_M")
    assert (bf16.name, final.name) == ("out-BF16.gguf", "out-Q4_K_M.gguf")
    assert gguf_artifact_paths(tmp_path, "out", None) == (bf16, bf16)

    modelfile = "FROM .\nPARAMETER temperature 0.7\n"
    assert mtp_modelfile_options(modelfile, False) == parse_modelfile(modelfile)


def test_without_the_option_a_qwen4_conversion_still_drops_the_head(tmp_path: Path, tools, no_hub):
    make_model(tmp_path / "outputs" / "q4", mtp=True)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    result = run_conversion(manager, new_item("q4", include_mtp=False))

    report = json.loads((tools / "report.json").read_text())
    assert result.name == "q4-BF16.gguf"
    assert report["argv"][-1] == "--no-mtp"
    assert report["source"] == str(tmp_path / "outputs" / "q4")  # no staging view
    assert no_hub == []


def test_mtp_and_plain_artifacts_never_share_a_name(tmp_path: Path):
    for quantize in (None, "q2_K", "q3_K_M", "q4_K_M", "q6_K", "q8_0"):
        plain = set(gguf_artifact_paths(tmp_path, "out", quantize))
        with_head = set(gguf_artifact_paths(tmp_path, "out", quantize, include_mtp=True))
        assert plain.isdisjoint(with_head), quantize
        assert all(path.parent == tmp_path / ".gguf" / "out" for path in plain | with_head)
    bf16, final = gguf_artifact_paths(tmp_path, "out", "q4_K_M", include_mtp=True)
    assert (bf16.name, final.name) == ("out-MTP-BF16.gguf", "out-MTP-Q4_K_M.gguf")


def test_a_kept_gguf_is_reused_only_by_an_import_with_the_same_setting(tmp_path: Path, tools, no_hub):
    make_model(tmp_path / "outputs" / "q4", mtp=True)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    plain_bf16, plain_final = gguf_artifact_paths(tmp_path / "outputs", "q4", "q4_K_M")
    plain_final.parent.mkdir(parents=True)
    plain_final.write_bytes(b"plain-quantized")

    result = run_conversion(manager, new_item("q4", include_mtp=True, quantize="q4_K_M"))

    assert result.name == "q4-MTP-Q4_K_M.gguf" and result.read_bytes() == b"quantized"
    assert json.loads((tools / "report.json").read_text())["argv"][-2:] == ["--outtype", "bf16"]
    assert plain_final.read_bytes() == b"plain-quantized"  # neither reused nor overwritten
    (tools / "report.json").unlink()
    assert run_conversion(manager, new_item("q4", include_mtp=False, quantize="q4_K_M")) == plain_final
    assert not (tools / "report.json").exists()  # reused, nothing converted


# --- on: where the head comes from -------------------------------------------------


def test_a_source_with_its_own_head_converts_without_no_mtp(tmp_path: Path, tools, no_hub):
    source = make_model(tmp_path / "outputs" / "q4", mtp=True)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    before = tree_digest(source)

    result = run_conversion(manager, new_item("q4", include_mtp=True))

    report = json.loads((tools / "report.json").read_text())
    assert result.name == "q4-MTP-BF16.gguf"
    assert "--no-mtp" not in report["argv"]
    assert report["source"] == str(source)  # its own weights, converted as they are
    assert not any(name.startswith("model-mtp") for name in report["files"])
    assert tree_digest(source) == before
    log = (manager._directory("mtp-test") / "run.log").read_text()
    assert "已有 4 個 mtp.* 張量" in log and no_hub == []


def test_the_base_head_is_copied_exactly_into_the_staging_view_only(tmp_path: Path, tools, no_hub):
    outputs, data = tmp_path / "outputs", tmp_path / "data"
    base = make_model(outputs / "base", mtp=True, label="base")
    source = make_model(outputs / "merged", mtp=False, label="merged")
    (source / "tokenizer_config.json").write_text(json.dumps({"extra_special_tokens": ["<|video|>"]}))
    record_merge(data, "merged", "base")
    manager = OllamaImportManager(outputs, data)
    before = tree_digest(source)

    result = run_conversion(manager, new_item("merged", include_mtp=True))

    report = json.loads((tools / "report.json").read_text())
    assert result.name == "merged-MTP-BF16.gguf"
    assert "--no-mtp" not in report["argv"]
    # Named like the output, so the GGUF metadata llama.cpp derives from the
    # directory name is that of a direct conversion.
    staged = Path(report["source"])
    assert staged.name == "merged" and staged != source
    assert MTP_WEIGHT_FILE in report["files"]
    # One extra file holding exactly the head: same names, dtypes, shapes, bytes.
    copied = tensor_bytes(tools / MTP_WEIGHT_FILE)
    original = tensor_bytes(base / "model-00002-of-00002.safetensors")
    assert copied == {name: original[name] for name in MTP_TENSORS}
    # The index names it, since llama.cpp reads no file the index leaves out.
    for name in MTP_TENSORS:
        assert report["weight_map"][name] == MTP_WEIGHT_FILE
    source_map = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    assert {k: v for k, v in report["weight_map"].items() if k not in MTP_TENSORS} == source_map
    # The tokenizer normalization still happens in the same view.
    assert "tokenizer_config.json" in report["files"]
    # The output is untouched and the staging view is gone.
    assert tree_digest(source) == before
    assert not list((outputs / ".gguf" / "merged").glob(".source-*"))
    log = (manager._directory("mtp-test") / "run.log").read_text()
    assert "改從基底模型 outputs/base（依LoRA 合併紀錄）帶入 4 個張量" in log
    assert f"→ 暫存視圖的 {MTP_WEIGHT_FILE}" in log


def test_a_single_file_source_gets_the_head_by_file_name(tmp_path: Path, tools, no_hub):
    outputs, data = tmp_path / "outputs", tmp_path / "data"
    make_model(outputs / "base", mtp=True, sharded=False)
    make_model(outputs / "merged", mtp=False, sharded=False)
    record_merge(data, "merged", "base")

    run_conversion(OllamaImportManager(outputs, data), new_item("merged", include_mtp=True))

    report = json.loads((tools / "report.json").read_text())
    # Without an index llama.cpp reads every model*.safetensors.
    assert {"model.safetensors", MTP_WEIGHT_FILE} <= set(report["files"])
    assert set(tensor_bytes(tools / MTP_WEIGHT_FILE)) == set(MTP_TENSORS)


def test_write_mtp_safetensors_round_trips(tmp_path: Path):
    base = make_model(tmp_path / "base", mtp=True)
    tensors = directory_mtp_tensors(base)
    target = tmp_path / "head.safetensors"

    size = write_mtp_safetensors(tensors, target)

    assert size == target.stat().st_size
    start, header = read_safetensors_header(target)
    assert start % 8 == 0  # header padded to 8 bytes, as Safetensors writers do
    assert tensor_bytes(target) == {
        name: value for name, value in tensor_bytes(base / "model-00002-of-00002.safetensors").items()
        if name in MTP_TENSORS
    }


def test_the_base_is_followed_through_an_output_that_lost_its_head(tmp_path: Path, no_hub):
    outputs, data = tmp_path / "outputs", tmp_path / "data"
    make_model(outputs / "original", mtp=True)
    make_model(outputs / "middle", mtp=False)
    make_model(outputs / "top", mtp=False)
    record_merge(data, "top", "middle", task_id="a")
    job = data / "jobs" / "j1" / "job.json"
    job.parent.mkdir(parents=True)
    job.write_text(json.dumps({
        "status": "completed", "output_directory": "/outputs/middle", "finished_at": "2026-12-01",
        "request": {"model": "/outputs/original", "export_strategy": "merge"},
    }))
    manager = OllamaImportManager(outputs, data)

    plan = manager.mtp_plan(outputs / "top", "top")

    assert plan.origin == "base" and plan.base == "outputs/original"
    assert "LoRA 合併紀錄" in plan.found_by and "Heretic 任務紀錄" in plan.found_by


def test_a_hub_base_is_read_from_the_cache_and_only_head_shards_are_downloaded(tmp_path: Path, monkeypatch):
    outputs, data = tmp_path / "outputs", tmp_path / "data"
    remote = make_model(tmp_path / "remote", mtp=True, label="hub")
    make_model(outputs / "merged", mtp=False)
    record_merge(data, "merged", "Qwen/Qwen4-Test")
    cache = tmp_path / "hub-cache" / "abc123commit"
    cache.mkdir(parents=True)
    for name in ("config.json", "model.safetensors.index.json"):
        shutil.copy(remote / name, cache / name)
    calls = []

    def download(repo_id, filename, *, revision=None, token=None, local_files_only=False, **kwargs):
        calls.append((filename, revision, local_files_only, token))
        assert repo_id == "Qwen/Qwen4-Test"
        if (cache / filename).is_file():
            return str(cache / filename)
        if local_files_only:
            raise FileNotFoundError(filename)
        shutil.copy(remote / filename, cache / filename)
        return str(cache / filename)

    monkeypatch.setattr("app.ollama_import.hf_hub_download", download)
    monkeypatch.setattr(
        "app.ollama_import.fetch_repo_files",
        lambda repo_id, revision, token: [{"name": "model-00002-of-00002.safetensors", "size": 10}],
    )
    manager = OllamaImportManager(outputs, data)

    # The form's check stays on this machine: the shard is missing, so pending.
    status = manager.mtp_status(outputs / "merged", "merged")
    assert status["available"] and status["pending"] and status["base"] == "Qwen/Qwen4-Test"
    assert all(local for _, _, local, _ in calls)

    item = new_item("merged", include_mtp=True)
    manager.current = item
    manager._persist(item)
    plan = manager.mtp_plan(outputs / "merged", "merged", hf_token="secret", fetch="weights", item=item)

    downloaded = [(name, revision, token) for name, revision, local, token in calls if not local]
    assert downloaded == [("model-00002-of-00002.safetensors", "abc123commit", "secret")]
    assert {tensor.name for tensor in plan.tensors} == set(MTP_TENSORS)
    assert all(tensor.path.parent == cache for tensor in plan.tensors)
    log = (manager._directory("mtp-test") / "run.log").read_text()
    assert "從 Hugging Face 下載 1 個分片" in log


# --- fail fast -----------------------------------------------------------------------


def start_args() -> dict:
    return dict(model_name="m:latest", base_url="http://ollama:11434", quantize="q4_K_M", modelfile="FROM .")


def test_other_architectures_are_refused_and_keep_todays_behaviour(tmp_path: Path, no_hub):
    outputs = tmp_path / "outputs"
    other = make_model(outputs / "gemma", mtp=False, config={"architectures": ["Gemma4UnifiedForConditionalGeneration"]})
    manager = OllamaImportManager(outputs, tmp_path / "data")

    with pytest.raises(ValueError, match="只支援 Qwen4MoeForConditionalGeneration"):
        manager.start("gemma", include_mtp=True, **start_args())
    assert manager.current is None
    assert manager.mtp_status(other, "gemma")["code"] == "architecture"
    assert "沒有宣告 MTP 層" in mtp_scope_error(qwen4_config(mtp_num_hidden_layers=0))
    assert mtp_scope_error(qwen4_config()) is None


def test_the_safetensors_path_and_ready_made_ggufs_are_refused(tmp_path: Path, no_hub):
    make_model(tmp_path / "outputs" / "q4", mtp=True)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    with pytest.raises(ValueError, match=re.escape(MTP_FORMAT_ERROR)):
        manager.start("q4", import_format="safetensors", include_mtp=True, **start_args())
    with pytest.raises(ValueError, match="現成 GGUF"):
        manager.start_from_hf("org/repo", "main", gguf_file="m-Q4_K_M.gguf", include_mtp=True, **start_args())
    with pytest.raises(ValueError, match=re.escape(MTP_FORMAT_ERROR)):
        manager.start_from_hf("org/repo", "main", import_format="safetensors", include_mtp=True, **start_args())
    assert manager.current is None and no_hub == []


@pytest.mark.parametrize(
    "case, message",
    [
        ("no_base", "找不到它的基底模型"),
        ("base_without_head", "同樣沒有 mtp.* 張量"),
        ("hidden_size", "config 不符（hidden_size）"),
        ("vocab_size", "config 不符（vocab_size）"),
        ("mtp_block", "config 不符（mtp）"),
        ("architecture", "config 不符（architectures）"),
        ("missing_base", "找不到這個模型"),
    ],
)
def test_an_unusable_base_stops_the_import_before_anything_starts(tmp_path: Path, tools, no_hub, case, message):
    outputs, data = tmp_path / "outputs", tmp_path / "data"
    make_model(outputs / "merged", mtp=False)
    base_config = {
        "hidden_size": qwen4_config(hidden_size=16),
        "vocab_size": qwen4_config(vocab_size=32),
        "mtp_block": qwen4_config(mtp={"num_hidden_layers": 2}),
        "architecture": {**qwen4_config(), "architectures": ["Qwen4ForConditionalGeneration"]},
    }.get(case)
    if case != "missing_base":
        make_model(outputs / "base", mtp=case != "base_without_head", config=base_config)
    if case != "no_base":
        record_merge(data, "merged", "base")
    manager = OllamaImportManager(outputs, data)

    with pytest.raises(ValueError, match=message):
        manager.start("merged", include_mtp=True, **start_args())
    assert manager.current is None
    # And at import time (the base may have changed since), before converting.
    with pytest.raises(RuntimeError, match=message):
        run_conversion(manager, new_item("merged", include_mtp=True))
    assert not (tools / "report.json").exists()
    assert not list((outputs / ".gguf" / "merged").glob("*.gguf*"))


def test_config_mismatch_lists_the_differing_keys():
    assert mtp_config_mismatch(qwen4_config(), qwen4_config()) == []
    assert mtp_config_mismatch(qwen4_config(), qwen4_config(hidden_size=9, num_experts=8)) == [
        "hidden_size", "num_experts",
    ]
    # Values that do not shape the head may differ.
    assert mtp_config_mismatch(qwen4_config(), qwen4_config(rope_theta=1, dtype="float16")) == []


def test_mtp_names_follow_the_converters_rules():
    assert is_mtp_tensor_name("mtp.fc.weight")
    assert is_mtp_tensor_name("model.mtp.layers.0.mlp.gate.weight")
    assert is_mtp_tensor_name("model.language_model.mtp.norm.weight")
    assert not is_mtp_tensor_name("model.language_model.layers.0.mtp_gate.weight")
    assert not is_mtp_tensor_name("lm_head.weight")


# --- finding the base ----------------------------------------------------------------


def test_merge_records_name_the_base_newest_first(tmp_path: Path):
    data = tmp_path / "data"
    assert recorded_merge_base(data, "out") is None
    record_merge(data, "out", "Qwen/Old", "2026-01-01T00:00:00+00:00", "old")
    record_merge(data, "out", "Qwen/New", "2026-06-01T00:00:00+00:00", "new")
    record_merge(data, "other", "Qwen/Other", "2026-12-01T00:00:00+00:00", "other")
    assert recorded_merge_base(data, "out") == ("Qwen/New", "LoRA 合併紀錄")

    jobs = data / "jobs"
    for job_id, strategy, finished, status in (
        ("adapter", "adapter", "2026-12-01", "completed"),
        ("failed", "merge", "2026-12-02", "failed"),
        ("merge", "merge", "2026-12-03", "completed"),
    ):
        (jobs / job_id).mkdir(parents=True)
        (jobs / job_id / "job.json").write_text(json.dumps({
            "status": status, "output_directory": "/outputs/job-out", "finished_at": finished,
            "request": {"model": f"org/{job_id}", "export_strategy": strategy},
        }))
    assert recorded_merge_base(data, "job-out") == ("org/merge", "Heretic 任務紀錄")


def test_base_locations(tmp_path: Path):
    outputs = tmp_path / "outputs"
    assert mtp_base_location("Qwen/Qwen4-35B-A3B", outputs) == ("hf", "Qwen/Qwen4-35B-A3B")
    assert mtp_base_location("my-output", outputs) == ("local", outputs / "my-output")
    assert mtp_base_location("/outputs/my-output", outputs) == ("local", outputs / "my-output")
    assert mtp_base_location("./outputs/my-output", outputs) == ("local", outputs / "my-output")
    assert mtp_base_location("/models/base", outputs) == ("local", Path("/models/base"))
    assert mtp_base_location("a/b/c", outputs) is None
    assert mtp_base_location(" ", outputs) is None


def test_model_cards_name_only_hub_ids(tmp_path: Path):
    card = tmp_path / "README.md"
    assert model_card_base(card) is None
    card.write_text("---\nbase_model: Qwen/Qwen4-35B-A3B\nlicense: apache-2.0\n---\n# Body\n")
    assert model_card_base(card) == "Qwen/Qwen4-35B-A3B"
    card.write_text("---\nbase_model:\n  - Qwen/Qwen4-35B-A3B\n---\n")
    assert model_card_base(card) == "Qwen/Qwen4-35B-A3B"
    card.write_text("---\nbase_model:\n  - org/a\n  - org/b\n---\n")
    assert model_card_base(card) is None  # a merge of several: no single head
    card.write_text("---\nbase_model: /etc\n---\n")
    assert model_card_base(card) is None
    card.write_text("no front matter\nbase_model: org/a\n")
    assert model_card_base(card) is None
    card.write_text("---\nbase_model: [unclosed\n---\n")
    assert model_card_base(card) is None


def test_a_download_names_its_base_through_the_model_card(tmp_path: Path, monkeypatch):
    outputs = tmp_path / "outputs"
    make_model(outputs / "org--model", mtp=False, card="---\nbase_model: Qwen/Qwen4-Test\n---\n")
    remote = make_model(tmp_path / "remote", mtp=True)
    monkeypatch.setattr(
        "app.ollama_import.hf_hub_download",
        lambda repo_id, filename, **kwargs: str(remote / filename),
    )
    manager = OllamaImportManager(outputs, tmp_path / "data")

    status = manager.mtp_status(outputs / "org--model", "org--model")

    assert status["available"] and status["base"] == "Qwen/Qwen4-Test"
    assert status["found_by"] == "模型卡（README.md）的 base_model" and status["tensors"] == 4


def test_a_repo_is_checked_before_its_download(tmp_path: Path, monkeypatch):
    remote = {
        "org/fine-tune": make_model(tmp_path / "fine-tune", mtp=False, card="---\nbase_model: org/base\n---\n"),
        "org/base": make_model(tmp_path / "base", mtp=True),
        "org/own-head": make_model(tmp_path / "own-head", mtp=True),
        "org/llama": make_model(tmp_path / "llama", mtp=False, config={"architectures": ["LlamaForCausalLM"]}),
        "org/orphan": make_model(tmp_path / "orphan", mtp=False),
    }
    fetched = []

    def download(repo_id, filename, **kwargs):
        fetched.append((filename, kwargs.get("local_files_only", False)))
        path = remote[repo_id] / filename
        if not path.is_file():
            raise FileNotFoundError(filename)
        return str(path)

    monkeypatch.setattr("app.ollama_import.hf_hub_download", download)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    carried = manager.repo_mtp_status("org/fine-tune", "main", None)
    assert carried["available"] and carried["origin"] == "base" and carried["base"] == "org/base"
    own = manager.repo_mtp_status("org/own-head", "main", None)
    assert own["available"] and own["origin"] == "source" and own["pending"]
    assert manager.repo_mtp_status("org/llama", "main", None)["code"] == "architecture"
    assert manager.repo_mtp_status("org/orphan", "main", None)["code"] == "no_base"
    # Weights are at most looked up in the cache, never downloaded.
    assert not any(name.endswith(".safetensors") and not local for name, local in fetched)

    monkeypatch.setattr("app.ollama_import.fetch_repo_files", lambda *args: [{"name": "model.safetensors.index.json", "size": 1}])
    with pytest.raises(ValueError, match="找不到基底模型"):
        manager.start_from_hf("org/orphan", "main", include_mtp=True, **start_args())
    assert manager.current is None


# --- Modelfile, records, API, page -----------------------------------------------------


def test_the_draft_parameter_is_added_unless_the_modelfile_sets_it():
    assert mtp_modelfile_options("FROM .", True) == {"parameters": {MTP_DRAFT_PARAMETER: 4}}
    options = mtp_modelfile_options("FROM .\nPARAMETER temperature 0.6\nSYSTEM hi\n", True)
    assert options["parameters"] == {"temperature": 0.6, MTP_DRAFT_PARAMETER: 4} and options["system"] == "hi"
    for value in (2, 0):
        assert mtp_modelfile_options(f"FROM .\nPARAMETER draft_num_predict {value}\n", True)["parameters"] == {
            MTP_DRAFT_PARAMETER: value
        }
    assert mtp_modelfile_options("FROM .", False) == {}


def run_import(tmp_path: Path, monkeypatch, include_mtp: bool, modelfile: str, version: str = "0.40.21"):
    outputs = tmp_path / "outputs"
    if not (outputs / "q4").exists():
        make_model(outputs / "q4", mtp=True)
    _, final = gguf_artifact_paths(outputs, "q4", "q4_K_M", include_mtp)
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_bytes(b"kept-gguf")  # reused: the run goes straight to upload and create
    created = {}

    class FakeClient:
        def __init__(self, base_url):
            pass

        def version(self):
            return {"version": version}

        def blob_exists(self, digest):
            return True

        def create(self, model_name, files, quantize, options):
            created.update(files=files, options=options)
            return {"status": "success"}

    monkeypatch.setattr("app.ollama_import.OllamaClient", FakeClient)
    manager = OllamaImportManager(outputs, tmp_path / "data")
    item = new_item("q4", include_mtp, "q4_K_M", modelfile)
    item.id = f"run-{len(list((tmp_path / 'data' / 'ollama_imports').glob('*')))}"  # one log per run
    item.status = "queued"
    manager.current = item
    manager._persist(item)
    manager._run(item.id)
    return item, created, (manager._directory(item.id) / "run.log").read_text()


def test_an_mtp_import_switches_drafting_on_when_creating_the_model(tmp_path: Path, monkeypatch, no_hub):
    item, created, log = run_import(tmp_path, monkeypatch, True, "FROM .\nPARAMETER temperature 0.7\n")
    assert item.status == "completed", item.error
    assert list(created["files"]) == ["q4-MTP-Q4_K_M.gguf"]
    assert created["options"]["parameters"] == {"temperature": 0.7, MTP_DRAFT_PARAMETER: 4}
    assert f"加入 PARAMETER {MTP_DRAFT_PARAMETER} 4" in log

    item, created, log = run_import(tmp_path, monkeypatch, True, "FROM .\nPARAMETER draft_num_predict 2\n")
    assert created["options"]["parameters"] == {MTP_DRAFT_PARAMETER: 2}
    assert "照原值使用" in log

    item, created, log = run_import(tmp_path, monkeypatch, False, "FROM .\nPARAMETER temperature 0.7\n")
    assert list(created["files"]) == ["q4-Q4_K_M.gguf"]
    assert created["options"] == {"parameters": {"temperature": 0.7}}
    assert MTP_DRAFT_PARAMETER not in log


def test_an_mtp_import_needs_an_ollama_that_drafts_even_with_a_kept_gguf(tmp_path: Path, monkeypatch, no_hub):
    item, created, _ = run_import(tmp_path, monkeypatch, True, "FROM .", version="0.40.20")
    assert item.status == "failed" and "0.40.21" in item.error and not created


def test_records_from_before_the_option_still_load(tmp_path: Path):
    data = tmp_path / "data"
    record = data / "ollama_imports" / "old" / "import.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({
        "id": "old", "status": "completed", "output_name": "q4", "model_name": "m", "base_url": "http://o:11434",
        "quantize": "q4_K_M", "created_at": "2026-12-01T00:00:00+00:00", "modelfile": "FROM .",
        "resolved_format": "gguf", "phase": "completed", "attach_projector": False,
    }))
    manager = OllamaImportManager(tmp_path / "outputs", data)
    assert manager.current is not None and manager.current.id == "old"
    assert manager.current.include_mtp is False


def test_outputs_list_their_mtp_status_and_delete_removes_mtp_artifacts(tmp_path: Path, no_hub):
    outputs = tmp_path / "outputs"
    make_model(outputs / "q4", mtp=True)
    manager = OllamaImportManager(outputs, tmp_path / "data")
    [listed] = manager.list_outputs()
    assert listed["mtp"]["available"] and listed["mtp"]["origin"] == "source" and listed["mtp"]["tensors"] == 4

    for path in (*gguf_artifact_paths(outputs, "q4", "q4_K_M", True), *gguf_artifact_paths(outputs, "q4", "q4_K_M")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"gguf")
    manager.delete_output("q4")
    assert not (outputs / ".gguf" / "q4").exists() and not (outputs / "q4").exists()


def test_the_api_passes_the_option_and_the_token_only_for_it(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module
    from app.main import OllamaHFImportRequest, OllamaImportRequest

    assert OllamaImportRequest(output_name="o", model_name="m", base_url="http://o:11434").include_mtp is False
    assert OllamaHFImportRequest(repo_id="a/b", model_name="m", base_url="http://o:11434", include_mtp=True).include_mtp

    monkeypatch.setattr(main_module, "hf_token_store", SimpleNamespace(get=lambda: "stored-token"))
    calls = []

    def fake_start(*args, **kwargs):
        calls.append(kwargs)
        return new_item("o", kwargs.get("include_mtp", False))

    manager = SimpleNamespace(
        start=fake_start, start_from_hf=fake_start,
        repo_mtp_status=lambda repo_id, revision, token: {"available": False, "code": "no_base", "repo": repo_id, "token": token},
    )
    monkeypatch.setattr(main_module, "ollama_manager", manager)
    client = TestClient(main_module.app)
    body = {"output_name": "o", "model_name": "m:latest", "base_url": "http://ollama:11434"}

    assert client.post("/api/ollama/import", json=body).status_code == 202
    assert client.post("/api/ollama/import", json={**body, "include_mtp": True}).status_code == 202
    assert [(call["include_mtp"], call["hf_token"]) for call in calls] == [(False, None), (True, "stored-token")]
    hf = {"repo_id": "org/model", "model_name": "m:latest", "base_url": "http://ollama:11434", "include_mtp": True}
    assert client.post("/api/ollama/import/hf", json=hf).status_code == 202
    assert calls[-1]["include_mtp"] is True
    status = client.get("/api/hf/mtp", params={"repo_id": "org/model"}).json()
    assert status == {"available": False, "code": "no_base", "repo": "org/model", "token": "stored-token"}
    assert client.get("/api/hf/mtp", params={"repo_id": "bad id"}).status_code == 400


def test_the_page_has_the_toggle_and_every_language_has_its_strings():
    static = Path(__file__).resolve().parent.parent / "app" / "static"
    page = (static / "index.html").read_text(encoding="utf-8")
    application = (static / "app.js").read_text(encoding="utf-8")
    catalog = (static / "i18n.js").read_text(encoding="utf-8")
    for element in ("ollamaIncludeMtp", "ollamaMtpNote", "ollamaMtpField"):
        assert f'id="{element}"' in page
    assert 'name="include_mtp"' in page
    # Every static asset carries the same, current version tag.
    versions = re.findall(r"\?v=([\w-]+)", page)
    assert len(versions) >= 5 and set(versions) == {"20261215-1"}
    keys = set(re.findall(r"'(mtp\w+|includeMtp\w*)'", application)) | set(re.findall(r'data-i18n="(includeMtp\w*)"', page))
    assert {"includeMtp", "includeMtpHelp", "mtpFromBase", "mtpReasonNoBase", "mtpReasonGgufFile"} <= keys
    blocks = re.split(r"\n  '?(?:zh-TW|zh-CN|en|ja)'?: \{", catalog)[1:]
    assert len(blocks) == 4
    for block in blocks:
        missing = [key for key in keys if f" {key}:'" not in block]
        assert not missing, missing
    # Built with DOM properties: the reason is set as text, never as markup.
    assert "note.textContent = mtpNoteText(status)" in application
    assert "innerHTML" not in application[application.index("function currentMtpStatus"):application.index("async function detectRepoMtp")]
