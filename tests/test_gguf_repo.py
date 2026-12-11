"""Ready-made GGUF imports from a Hugging Face repo: listing, split sets, header checks."""

import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ollama_import import (
    OllamaImport,
    OllamaImportManager,
    RepoListingError,
    gguf_header_import_error,
    gguf_kind_from_name,
    merged_gguf_path,
    read_gguf_metadata,
    repo_gguf_entries,
    repo_gguf_local_path,
    resolve_repo_gguf,
    safetensors_repo_error,
)

GB = 1_000_000_000

# AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF as Hugging Face listed it (sizes
# rounded), trimmed to one file per Safetensors folder.
REFERENCE_REPO = [
    (".gitattributes", 2_000),
    ("LICENSE", 11_000),
    ("README.md", 9_000),
    ("Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf", 12_710_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00002-of-00002.gguf", 11_520_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf", 11_620_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf", 11_520_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf", 19_570_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf", 11_520_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf", 22_630_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf", 12_800_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf", 24_500_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf", 14_080_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00001-of-00002.gguf", 28_290_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-Q5_K_M-00002-of-00002.gguf", 15_360_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-Q6_K-00001-of-00002.gguf", 32_380_000_000),
    ("Qwen4-35B-A3B-Uncensored-AD-Q6_K-00002-of-00002.gguf", 21_760_000_000),
    ("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 110_000_000),
    ("Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf", 38_230_000_000),
    ("Qwen4-35B-A3B-Uncensored-Q8_0-00002-of-00002.gguf", 21_760_000_000),
    ("bf16/config.json", 5_000),
    ("bf16/model-00001-of-00033.safetensors", 3_840_000_000),
    ("bf16/model.safetensors.index.json", 90_000),
    ("fp8/model-00001-of-00033.safetensors", 1_920_000_000),
    ("fp8/model.safetensors.index.json", 9_000_000),
    ("mmproj-Qwen4-35B-A3B-BF16.gguf", 900_000_000),
    ("mmproj-Qwen4-35B-A3B-F16.gguf", 900_000_000),
    ("nvfp4/model-00001-of-00033.safetensors", 1_920_000_000),
    ("nvfp4/model.safetensors.index.json", 9_000_000),
    ("recompute-20261205/Qwen4-35B-A3B-Uncensored-LoRA.gguf", 110_000_000),
    ("recompute-20261205/README.md", 3_000),
    ("recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf", 19_570_000_000),
    ("recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf", 11_520_000_000),
    ("recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf", 38_580_000_000),
]


def listing(files) -> list[dict]:
    return [{"name": name, "size": size} for name, size in files]


def fake_api(files, calls: list | None = None):
    class FakeApi:
        def model_info(self, repo_id, revision=None, token=None, files_metadata=False):
            if calls is not None:
                calls.append((repo_id, revision, token))
            return SimpleNamespace(
                siblings=[SimpleNamespace(rfilename=name, size=size) for name, size in files]
            )

    return FakeApi


# --- a minimal GGUF writer -------------------------------------------------

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _string(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def _value(value_type: int, value) -> bytes:
    if value_type == 8:
        return _string(value)
    if value_type == 9:
        element_type, items = value
        return struct.pack("<IQ", element_type, len(items)) + b"".join(
            _value(element_type, item) for item in items
        )
    return struct.pack("<" + SCALARS[value_type], value)


def gguf_bytes(*pairs, version: int = 3) -> bytes:
    """GGUF header bytes holding pairs of (key, value type, value) and no tensors."""
    data = b"GGUF" + struct.pack("<IQQ", version, 0, len(pairs))
    for key, value_type, value in pairs:
        data += _string(key) + struct.pack("<I", value_type) + _value(value_type, value)
    return data


def model_gguf(general_type: str | None = "model", arch: str = "llama", split_count: int | None = None) -> bytes:
    pairs = [("general.architecture", 8, arch)]
    if general_type is not None:
        pairs.append(("general.type", 8, general_type))
    # A tokenizer-sized string array and a float array the reader has to skip.
    pairs.append(("tokenizer.ggml.tokens", 9, (8, [f"tok{i}" for i in range(2_000)])))
    pairs.append(("tokenizer.ggml.scores", 9, (6, [0.5] * 2_000)))
    if split_count is not None:
        pairs.append(("split.no", 2, 0))
        pairs.append(("split.count", 2, split_count))
    return gguf_bytes(*pairs) + b"\0" * 64


# --- listing ----------------------------------------------------------------


def test_reference_repo_lists_split_sets_as_one_entry_and_non_models_last():
    entries = repo_gguf_entries(listing(REFERENCE_REPO))
    shown = [(entry["display_name"], entry["kind"], entry["part_count"]) for entry in entries]

    assert shown == [
        ("Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf", "model", 2),
        ("Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf", "model", 2),
        ("Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf", "model", 2),
        ("Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf", "model", 2),
        ("Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf", "model", 2),
        ("Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf", "model", 2),
        ("Qwen4-35B-A3B-Uncensored-AD-Q6_K.gguf", "model", 2),
        ("Qwen4-35B-A3B-Uncensored-Q8_0.gguf", "model", 2),
        ("recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf", "model", 2),
        ("recompute-20261205/gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf", "model", 1),
        ("mmproj-Qwen4-35B-A3B-BF16.gguf", "projector", 1),
        ("mmproj-Qwen4-35B-A3B-F16.gguf", "projector", 1),
        ("Qwen4-35B-A3B-Uncensored-LoRA.gguf", "adapter", 1),
        ("recompute-20261205/Qwen4-35B-A3B-Uncensored-LoRA.gguf", "adapter", 1),
    ]
    q4 = entries[4]
    # The selection value is the first part; the size is the whole set's.
    assert q4["name"] == "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"
    assert q4["size"] == 38_580_000_000
    assert [part["name"] for part in q4["parts"]] == [
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf",
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf",
    ]
    assert q4["missing"] == [] and q4["directory"] == ""
    assert entries[9]["directory"] == "recompute-20261205/gguf"


def test_listing_marks_incomplete_sets_and_drops_unsafe_paths():
    entries = repo_gguf_entries(
        listing(
            [
                ("m-Q4-00001-of-00003.gguf", 10),
                ("m-Q4-00003-of-00003.gguf", 10),
                ("m-Q5-00002-of-00002.gguf", 10),
                # Same prefix in another folder is another set.
                ("sub/m-Q4-00001-of-00001.gguf", 10),
                (".hidden/m.gguf", 10),
                ("a/./m.gguf", 10),
                ("a/../m.gguf", 10),
                ("a\\m.gguf", 10),
                ("model.bin", 10),
            ]
        )
    )
    by_name = {entry["display_name"]: entry for entry in entries}

    assert sorted(by_name) == ["m-Q4.gguf", "m-Q5.gguf", "sub/m-Q4.gguf"]
    assert by_name["m-Q4.gguf"]["missing"] == [2]
    assert by_name["m-Q4.gguf"]["size"] == 20
    # Without its first part the set is still named after it (and unusable).
    assert by_name["m-Q5.gguf"]["name"] == "m-Q5-00001-of-00002.gguf"
    assert by_name["m-Q5.gguf"]["missing"] == [1]
    assert by_name["sub/m-Q4.gguf"]["missing"] == []


def test_kind_guess_looks_at_the_file_name_only():
    assert gguf_kind_from_name("mmproj-model-f16.gguf") == "projector"
    assert gguf_kind_from_name("Qwen2.5-VL-7B-mmproj-F16.gguf") == "projector"
    assert gguf_kind_from_name("Qwen4-35B-A3B-Uncensored-LoRA.gguf") == "adapter"
    assert gguf_kind_from_name("sub/my_lora.gguf") == "adapter"
    assert gguf_kind_from_name("model-adapter-f16.gguf") == "adapter"
    # Not a "lora" token, and a folder name does not count.
    assert gguf_kind_from_name("Flora-7B-Q4_K_M.gguf") == "model"
    assert gguf_kind_from_name("lora/Model-Q4_K_M.gguf") == "model"


def test_selection_must_be_a_complete_entry_of_the_listing():
    entries = repo_gguf_entries(
        listing(
            [
                ("a/m-Q4-00001-of-00002.gguf", 10),
                ("a/m-Q4-00002-of-00002.gguf", 10),
                ("m-Q5-00001-of-00002.gguf", 10),
                ("m-Q8_0.gguf", 10),
            ]
        )
    )

    assert resolve_repo_gguf(entries, "m-Q8_0.gguf")["parts"] == [{"name": "m-Q8_0.gguf", "size": 10, "sha256": None}]
    assert len(resolve_repo_gguf(entries, "a/m-Q4-00001-of-00002.gguf")["parts"]) == 2
    with pytest.raises(ValueError, match="沒有可匯入的 GGUF"):
        resolve_repo_gguf(entries, "a/m-Q4-00002-of-00002.gguf")
    with pytest.raises(ValueError, match="沒有可匯入的 GGUF"):
        resolve_repo_gguf(entries, "m-Q2.gguf")
    with pytest.raises(ValueError, match="不完整"):
        resolve_repo_gguf(entries, "m-Q5-00001-of-00002.gguf")
    with pytest.raises(ValueError, match="路徑"):
        resolve_repo_gguf(entries, "../m-Q8_0.gguf")


def test_local_paths_stay_inside_the_download_directory(tmp_path: Path):
    directory = tmp_path / ".gguf" / "org--model"
    directory.mkdir(parents=True)

    assert repo_gguf_local_path(directory, "sub/m.gguf") == directory / "sub" / "m.gguf"
    for name in ("../m.gguf", "/etc/m.gguf", "sub/../../m.gguf", ".m.gguf", "a\\..\\m.gguf"):
        with pytest.raises(ValueError):
            repo_gguf_local_path(directory, name)
    # A link planted inside the directory still cannot lead out of it.
    (directory / "link").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="超出"):
        repo_gguf_local_path(directory, "link/m.gguf")
    # A merge has a folder of its own per set, where no repo file can download.
    assert merged_gguf_path(directory, "sub/m-Q4-00001-of-00002.gguf") == (
        directory / ".merged" / "sub" / "m-Q4-of-00002" / "m-Q4.gguf"
    )
    assert merged_gguf_path(directory, "sub/m-Q4-00001-of-00003.gguf").parent.name == "m-Q4-of-00003"


# --- GGUF header ------------------------------------------------------------


def test_header_reader_returns_wanted_keys_and_seeks_past_the_rest(tmp_path: Path):
    path = tmp_path / "m.gguf"
    path.write_bytes(
        gguf_bytes(
            ("general.architecture", 8, "qwen4moe"),
            ("tokenizer.ggml.tokens", 9, (8, ["a", "bb", "ccc"] * 1000)),
            ("nested", 9, (9, [(4, [1, 2]), (8, ["x"])])),
            ("general.alignment", 4, 32),
            ("general.type", 8, "model"),
            ("split.count", 2, 2),
        )
        + b"\0" * 32
    )

    assert read_gguf_metadata(path) == {
        "general.architecture": "qwen4moe",
        "general.type": "model",
        "split.count": 2,
    }
    assert read_gguf_metadata(path, frozenset({"general.alignment"})) == {"general.alignment": 32}


def test_header_reader_rejects_what_is_not_a_readable_gguf(tmp_path: Path):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGML" + b"\0" * 60)
    with pytest.raises(ValueError, match="magic"):
        read_gguf_metadata(path)
    path.write_bytes(gguf_bytes(("general.type", 8, "model"), version=1))
    with pytest.raises(ValueError, match="版本"):
        read_gguf_metadata(path)
    whole = gguf_bytes(("general.architecture", 8, "llama"), ("general.type", 8, "model"))
    path.write_bytes(whole[:-3])
    with pytest.raises(ValueError, match="截斷"):
        read_gguf_metadata(path)
    # An array claiming more data than the file holds is not followed.
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _string("big") + struct.pack("<IIQ", 9, 4, 2**40))
    with pytest.raises(ValueError, match="上限"):
        read_gguf_metadata(path)
    # Nor does the walk run past the read limit.
    path.write_bytes(model_gguf())
    with pytest.raises(ValueError, match="上限"):
        read_gguf_metadata(path, limit=1024)


def test_header_check_refuses_adapters_projectors_and_lone_parts():
    assert gguf_header_import_error({"general.type": "model", "general.architecture": "llama"}) is None
    # Files written before general.type existed.
    assert gguf_header_import_error({"general.architecture": "llama"}) is None
    assert "adapter" in gguf_header_import_error({"general.type": "adapter", "adapter.type": "lora"})
    assert "adapter" in gguf_header_import_error({"general.architecture": "llama", "adapter.type": "lora"})
    assert "projector" in gguf_header_import_error({"general.type": "mmproj", "general.architecture": "clip"})
    assert "projector" in gguf_header_import_error({"general.architecture": "clip"})
    assert "imatrix" in gguf_header_import_error({"general.type": "imatrix"})
    assert "分片" in gguf_header_import_error({"general.type": "model", "split.count": 3})
    assert gguf_header_import_error({"general.type": "model", "split.count": 3}, expected_parts=3) is None
    assert "不符" in gguf_header_import_error({"split.count": 3}, expected_parts=2)
    # llama-gguf-split --merge leaves split.count = 0 in its output.
    assert gguf_header_import_error({"general.type": "model", "split.count": 0}) is None


# --- Safetensors fail-fast ---------------------------------------------------


def test_safetensors_error_says_what_the_reference_repo_has_instead():
    error = safetensors_repo_error(listing(REFERENCE_REPO))

    assert "model.safetensors" in error and "下載前停止" in error
    assert "10 個現成的模型 GGUF" in error and "9 個是分片組" in error
    assert "bf16/、fp8/、nvfp4/" in error
    assert safetensors_repo_error(listing([("model.safetensors", 1), ("config.json", 1)])) is None
    assert safetensors_repo_error(listing([("model.safetensors.index.json", 1)])) is None
    assert "PyTorch" in safetensors_repo_error(listing([("pytorch_model.bin", 1)]))
    assert "找不到" in safetensors_repo_error(listing([("README.md", 1)]))
    assert "都不是模型" in safetensors_repo_error(listing([("mmproj-f16.gguf", 1)]))


def test_hf_import_stops_before_downloading_a_repo_without_root_safetensors(tmp_path: Path, monkeypatch):
    def snapshot_download(**kwargs):
        raise AssertionError("nothing may be downloaded")

    monkeypatch.setattr("app.ollama_import.HfApi", fake_api(REFERENCE_REPO))
    monkeypatch.setattr("app.ollama_import.snapshot_download", snapshot_download)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    with pytest.raises(ValueError, match="bf16/"):
        manager.start_from_hf("org/model", "main", "m:latest", "http://ollama:11434", None, "FROM .")
    assert manager.current is None

    # An import that reaches the download some other way stops there too.
    item = OllamaImport(
        id="direct", status="running", output_name="org--model", model_name="m:latest",
        base_url="http://ollama:11434", quantize=None, created_at="now",
        repo_id="org/model", revision="main",
    )
    manager.current = item
    manager._persist(item)
    with pytest.raises(RuntimeError, match="下載前停止"):
        manager._ensure_download(item, tmp_path / "outputs" / "org--model", None)
    assert not (tmp_path / "outputs" / ".download-org--model").exists()


def test_hf_import_reports_a_listing_failure(tmp_path: Path, monkeypatch):
    class BrokenApi:
        def model_info(self, *args, **kwargs):
            raise OSError("network down")

    monkeypatch.setattr("app.ollama_import.HfApi", BrokenApi)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    with pytest.raises(RepoListingError, match="network down"):
        manager.start_from_hf("org/model", "main", "m:latest", "http://ollama:11434", None, "FROM .")
    with pytest.raises(RepoListingError):
        manager.start_from_hf(
            "org/model", "main", "m:latest", "http://ollama:11434", None, "FROM .",
            gguf_file="m-Q4_K_M.gguf",
        )


def test_reimporting_a_downloaded_safetensors_repo_needs_no_listing(tmp_path: Path, monkeypatch):
    # The fail-fast listing is only for a repo that still has to be downloaded.
    class BrokenApi:
        def model_info(self, *args, **kwargs):
            raise OSError("network down")

    def snapshot_download(**kwargs):
        raise AssertionError("an already downloaded repo is not downloaded again")

    def offline_client(url):
        raise RuntimeError("offline: the started import is not under test")

    monkeypatch.setattr("app.ollama_import.HfApi", BrokenApi)
    monkeypatch.setattr("app.ollama_import.snapshot_download", snapshot_download)
    monkeypatch.setattr("app.ollama_import.OllamaClient", offline_client)
    downloaded = tmp_path / "outputs" / "org--model"
    downloaded.mkdir(parents=True)
    (downloaded / "config.json").write_text('{"architectures": ["LlamaForCausalLM"]}')
    (downloaded / "model.safetensors").write_bytes(b"x" * 16)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    item = manager.start_from_hf("org/model", "main", "m:latest", "http://ollama:11434", None, "FROM .")
    wait(item)

    assert "沿用既有下載：org--model" in manager.get()["log"]
    assert item.status == "failed" and "offline" in item.error


# --- split sets end to end -----------------------------------------------------


def install_split_tool(tmp_path: Path, monkeypatch, merged: bytes, fail: bool = False) -> Path:
    """A stand-in llama-gguf-split: checks the parts like the real one, writes merged
    followed by the SHA-256 of the parts, so a merge of other parts differs."""
    tools = tmp_path / "llama.cpp"
    tool = tools / "build" / "bin" / "llama-gguf-split"
    tool.parent.mkdir(parents=True)
    payload = tmp_path / "merged-payload.gguf"
    payload.write_bytes(merged)
    tool.write_text(
        f"#!{sys.executable}\n"
        "import hashlib, pathlib, re, sys\n"
        "args = sys.argv[1:]\n"
        "if args == ['--help']:\n"
        "    sys.exit(0)\n"
        "assert args[0] == '--merge', args\n"
        "first, out = pathlib.Path(args[1]), pathlib.Path(args[2])\n"
        "if out.exists():\n"
        "    sys.exit('output file exists')\n"
        "m = re.match(r'(.+)-00001-of-(\\d{5})\\.gguf$', first.name)\n"
        "count = int(m[2])\n"
        "parts = b''\n"
        "for i in range(1, count + 1):\n"
        "    part = first.with_name(f'{m[1]}-{i:05d}-of-{count:05d}.gguf')\n"
        "    if not part.is_file():\n"
        "        sys.exit(f'missing {part.name}')\n"
        "    parts += part.read_bytes()\n"
        "    print(f'gguf_merge: reading metadata {part.name} ...\\x1b[3Ddone', flush=True)\n"
        f"payload = pathlib.Path({str(payload)!r}).read_bytes()\n"
        + ("out.write_bytes(payload[:16])\n" if fail else
           "out.write_bytes(payload + hashlib.sha256(parts).hexdigest().encode())\n")
        + f"sys.exit({1 if fail else 0})\n"
    )
    tool.chmod(0o755)
    monkeypatch.setattr("app.ollama_import.LLAMA_CPP_DIR", tools)
    return tool


class FakeOllama:
    uploaded: list[tuple[str, bytes]] = []
    created: dict = {}

    def __init__(self, base_url):
        pass

    def version(self):
        return {"version": "0.40.21"}

    def blob_exists(self, _digest):
        return False

    def upload_blob(self, path, digest, progress):
        FakeOllama.uploaded.append((path.name, path.read_bytes()))
        progress(path.stat().st_size, path.stat().st_size)

    def create(self, model_name, files, quantize, options):
        FakeOllama.created = {"model": model_name, "files": dict(files), "quantize": quantize}
        return {"status": "success"}


@pytest.fixture
def split_repo(tmp_path: Path, monkeypatch):
    """A repo with a two-part model set in a subfolder, and the fakes around it."""
    part1 = model_gguf(split_count=2)
    part2 = b"GGUF-second-part" + b"\1" * 100
    remote = {
        "gguf/Model-Q4_K_M-00001-of-00002.gguf": part1,
        "gguf/Model-Q4_K_M-00002-of-00002.gguf": part2,
        "mmproj-F16.gguf": model_gguf("mmproj", arch="clip"),
    }
    downloads: list[str] = []
    revisions: list[str] = []
    # The commit the listing resolves "main" to; a re-upload moves it.
    listing = {"commit": "commit-1"}

    class RepoApi:
        """Lists remote as it is now, with each file's LFS SHA-256 like the Hub."""

        def model_info(self, repo_id, revision=None, token=None, files_metadata=False):
            return SimpleNamespace(
                sha=listing["commit"],
                siblings=[
                    SimpleNamespace(
                        rfilename=name, size=len(data),
                        lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()),
                    )
                    for name, data in remote.items()
                ],
            )

    def hf_hub_download(*, repo_id, filename, revision, token, local_dir):
        downloads.append(filename)
        revisions.append(revision)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(remote[filename])
        (Path(local_dir) / ".cache" / "huggingface").mkdir(parents=True, exist_ok=True)
        return str(target)

    monkeypatch.setattr("app.ollama_import.HfApi", RepoApi)
    monkeypatch.setattr("app.ollama_import.hf_hub_download", hf_hub_download)
    monkeypatch.setattr("app.ollama_import.OllamaClient", FakeOllama)
    FakeOllama.uploaded, FakeOllama.created = [], {}
    merged = model_gguf(split_count=0) + b"merged-tensors"
    return SimpleNamespace(
        remote=remote, downloads=downloads, revisions=revisions, listing=listing,
        merged=merged, tmp_path=tmp_path,
    )


def merge_of(split_repo, *names: str) -> bytes:
    """What the stand-in tool writes for these remote parts, as they are now."""
    return split_repo.merged + hashlib.sha256(
        b"".join(split_repo.remote[name] for name in names)
    ).hexdigest().encode()


SET = ("gguf/Model-Q4_K_M-00001-of-00002.gguf", "gguf/Model-Q4_K_M-00002-of-00002.gguf")
MERGE_DIR = Path(".merged") / "gguf" / "Model-Q4_K_M-of-00002"


def wait(item: OllamaImport) -> None:
    for _ in range(200):
        if item.status in ("completed", "failed"):
            return
        time.sleep(0.025)
    raise AssertionError(f"import still {item.status}")


def start(manager: OllamaImportManager, gguf_file: str, **kwargs) -> OllamaImport:
    return manager.start_from_hf(
        "org/model", "main", "model:q4", "http://ollama:11434", None, "FROM .",
        gguf_file=gguf_file, **kwargs,
    )


def test_split_set_downloads_every_part_merges_and_uploads_one_file(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, split_repo.merged)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    phases = []
    original_set_phase = manager._set_phase
    monkeypatch.setattr(manager, "_set_phase", lambda item, phase: (phases.append(phase), original_set_phase(item, phase)))

    item = start(manager, "gguf/Model-Q4_K_M-00001-of-00002.gguf")
    wait(item)

    assert item.status == "completed", item.error
    assert split_repo.downloads == [
        "gguf/Model-Q4_K_M-00001-of-00002.gguf",
        "gguf/Model-Q4_K_M-00002-of-00002.gguf",
    ]
    assert phases == ["downloading", "merging", "uploading", "creating"]
    # Ollama gets the one merged file, under the set's name.
    assert FakeOllama.uploaded == [("Model-Q4_K_M.gguf", merge_of(split_repo, *SET))]
    # Every part came from the commit the listing resolved.
    assert split_repo.revisions == ["commit-1", "commit-1"]
    assert list(FakeOllama.created["files"]) == ["Model-Q4_K_M.gguf"]
    assert FakeOllama.created["quantize"] is None
    # Parts went after the merge, the merged file after the import, and the
    # subfolder with them.
    assert not (tmp_path / "outputs" / ".gguf" / "org--model").exists()
    log = manager.get()["log"]
    assert "合併 2 個分片 → Model-Q4_K_M.gguf" in log
    assert "\x1b" not in log and "reading metadata Model-Q4_K_M-00002-of-00002.gguf ...done" in log


def test_split_set_is_kept_merged_and_reused_without_downloading_again(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, split_repo.merged)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    item = start(manager, "gguf/Model-Q4_K_M-00001-of-00002.gguf", keep_intermediate=True)
    wait(item)
    assert item.status == "completed", item.error
    folder = tmp_path / "outputs" / ".gguf" / "org--model"
    # The merge and the record of its parts are left; the parts and their folder went.
    assert kept_files(folder) == [
        (MERGE_DIR / "Model-Q4_K_M.gguf").as_posix(),
        (MERGE_DIR / "Model-Q4_K_M.gguf.merge.json").as_posix(),
    ]
    record = json.loads((folder / MERGE_DIR / "Model-Q4_K_M.gguf.merge.json").read_text(encoding="utf-8"))
    assert record["commit"] == "commit-1"
    assert [part["sha256"] for part in record["parts"]] == [
        hashlib.sha256(split_repo.remote[name]).hexdigest() for name in SET
    ]

    # A later commit that leaves the set alone (a README edit) still reuses it.
    split_repo.listing["commit"] = "commit-2"
    split_repo.downloads.clear()
    item = start(manager, "gguf/Model-Q4_K_M-00001-of-00002.gguf", keep_intermediate=True)
    wait(item)
    assert item.status == "completed", item.error
    assert split_repo.downloads == []
    assert "沿用既有合併 GGUF：Model-Q4_K_M.gguf" in manager.get()["log"]
    assert FakeOllama.uploaded[-1] == ("Model-Q4_K_M.gguf", merge_of(split_repo, *SET))


def kept_files(folder: Path) -> list[str]:
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())


def test_kept_merge_of_an_earlier_upload_is_merged_again(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, split_repo.merged)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    item = start(manager, SET[0], keep_intermediate=True)
    wait(item)
    assert item.status == "completed", item.error
    old_merge = merge_of(split_repo, *SET)

    # The owner re-uploads the second part: same path, same size, new content.
    split_repo.remote[SET[1]] = b"GGUF-second-part" + b"\2" * 100
    split_repo.listing["commit"] = "commit-2"
    split_repo.downloads.clear()
    item = start(manager, SET[0], keep_intermediate=True)
    wait(item)

    assert item.status == "completed", item.error
    assert split_repo.downloads == list(SET)
    assert split_repo.revisions[-2:] == ["commit-2", "commit-2"]
    new_merge = merge_of(split_repo, *SET)
    assert new_merge != old_merge
    assert FakeOllama.uploaded[-1] == ("Model-Q4_K_M.gguf", new_merge)
    assert "無法證明" in manager.get()["log"]
    # The new merge is the one kept, and its record says so.
    folder = tmp_path / "outputs" / ".gguf" / "org--model" / MERGE_DIR
    assert (folder / "Model-Q4_K_M.gguf").read_bytes() == new_merge
    record = json.loads((folder / "Model-Q4_K_M.gguf.merge.json").read_text(encoding="utf-8"))
    assert record["commit"] == "commit-2"
    assert record["parts"][1]["sha256"] == hashlib.sha256(split_repo.remote[SET[1]]).hexdigest()


@pytest.mark.parametrize("damage", ["no record", "unreadable record", "file changed size"])
def test_a_merge_its_record_does_not_vouch_for_is_merged_again(split_repo, monkeypatch, damage):
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, split_repo.merged)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    item = start(manager, SET[0], keep_intermediate=True)
    wait(item)
    assert item.status == "completed", item.error
    folder = tmp_path / "outputs" / ".gguf" / "org--model" / MERGE_DIR
    if damage == "no record":
        (folder / "Model-Q4_K_M.gguf.merge.json").unlink()
    elif damage == "unreadable record":
        (folder / "Model-Q4_K_M.gguf.merge.json").write_text("{not json", encoding="utf-8")
    else:
        with (folder / "Model-Q4_K_M.gguf").open("ab") as handle:
            handle.write(b"x")

    split_repo.downloads.clear()
    item = start(manager, SET[0], keep_intermediate=True)
    wait(item)

    assert item.status == "completed", item.error
    assert split_repo.downloads == list(SET)
    assert (folder / "Model-Q4_K_M.gguf").read_bytes() == merge_of(split_repo, *SET)
    assert json.loads((folder / "Model-Q4_K_M.gguf.merge.json").read_text(encoding="utf-8"))["merged_size"] == len(
        merge_of(split_repo, *SET)
    )


def test_a_repo_single_file_and_a_merge_of_the_same_name_never_touch_each_other(split_repo, monkeypatch):
    # gguf/Model-Q4_K_M.gguf in the repo is a file of its own, next to the set
    # whose merge would carry the same name.
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, split_repo.merged)
    single = model_gguf("model") + b"single-file-quant"
    split_repo.remote["gguf/Model-Q4_K_M.gguf"] = single
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    folder = tmp_path / "outputs" / ".gguf" / "org--model"

    def run(selection: str) -> bytes:
        split_repo.downloads.clear()
        item = start(manager, selection, keep_intermediate=True)
        wait(item)
        assert item.status == "completed", item.error
        return FakeOllama.uploaded[-1][1]

    assert run("gguf/Model-Q4_K_M.gguf") == single
    # The set is not satisfied by the kept single file, and does not overwrite it.
    assert run(SET[0]) == merge_of(split_repo, *SET)
    assert split_repo.downloads == list(SET)
    assert (folder / "gguf" / "Model-Q4_K_M.gguf").read_bytes() == single
    # Nor is the single file satisfied by the kept merge, or written over it.
    assert run("gguf/Model-Q4_K_M.gguf") == single
    assert split_repo.downloads == []
    assert (folder / MERGE_DIR / "Model-Q4_K_M.gguf").read_bytes() == merge_of(split_repo, *SET)
    assert run(SET[0]) == merge_of(split_repo, *SET)
    assert split_repo.downloads == []


def test_two_sets_sharing_a_prefix_keep_separate_merges(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, split_repo.merged)
    three = tuple(f"gguf/Model-Q4_K_M-0000{index}-of-00003.gguf" for index in (1, 2, 3))
    split_repo.remote[three[0]] = model_gguf(split_count=3)
    split_repo.remote[three[1]] = b"GGUF-three-2" + b"\3" * 50
    split_repo.remote[three[2]] = b"GGUF-three-3" + b"\4" * 50
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    def run(selection: str) -> bytes:
        split_repo.downloads.clear()
        item = start(manager, selection, keep_intermediate=True)
        wait(item)
        assert item.status == "completed", item.error
        return FakeOllama.uploaded[-1][1]

    assert run(SET[0]) == merge_of(split_repo, *SET)
    assert run(three[0]) == merge_of(split_repo, *three)
    assert split_repo.downloads == list(three)
    # Each set's merge is still its own, and is reused as such.
    assert run(SET[0]) == merge_of(split_repo, *SET)
    assert run(three[0]) == merge_of(split_repo, *three)
    assert split_repo.downloads == []
    folder = tmp_path / "outputs" / ".gguf" / "org--model" / ".merged" / "gguf"
    assert sorted(path.name for path in folder.iterdir()) == ["Model-Q4_K_M-of-00002", "Model-Q4_K_M-of-00003"]


def test_leftover_parts_of_an_earlier_upload_are_downloaded_again(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, split_repo.merged, fail=True)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    item = start(manager, SET[0])
    wait(item)
    assert item.status == "failed"

    # Between the failed merge and the retry, the second part is re-uploaded.
    split_repo.remote[SET[1]] = b"GGUF-second-part" + b"\5" * 100
    split_repo.listing["commit"] = "commit-2"
    install_split_tool(tmp_path / "fixed", monkeypatch, split_repo.merged)
    split_repo.downloads.clear()
    item = start(manager, SET[0], keep_intermediate=True)
    wait(item)

    assert item.status == "completed", item.error
    assert split_repo.downloads == [SET[1]]
    assert FakeOllama.uploaded[-1][1] == merge_of(split_repo, *SET)
    assert "既有分片與 repo 目前的內容不符" in manager.get()["log"]


def test_a_merge_whose_header_is_refused_goes_with_its_record(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, model_gguf("adapter", split_count=0))
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    item = start(manager, SET[0], keep_intermediate=True)
    wait(item)

    assert item.status == "failed" and "adapter" in item.error
    assert not (tmp_path / "outputs" / ".gguf" / "org--model").exists()


def test_failed_merge_removes_the_partial_and_keeps_the_parts_for_a_retry(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, split_repo.merged, fail=True)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    item = start(manager, "gguf/Model-Q4_K_M-00001-of-00002.gguf")
    wait(item)

    assert item.status == "failed" and "合併分片失敗" in item.error
    # No merge, record or empty .merged/ folder is left behind.
    assert not (tmp_path / "outputs" / ".gguf" / "org--model" / ".merged").exists()
    folder = tmp_path / "outputs" / ".gguf" / "org--model" / "gguf"
    assert sorted(path.name for path in folder.iterdir()) == [
        "Model-Q4_K_M-00001-of-00002.gguf",
        "Model-Q4_K_M-00002-of-00002.gguf",
    ]

    install_split_tool(tmp_path / "fixed", monkeypatch, split_repo.merged)
    split_repo.downloads.clear()
    item = start(manager, "gguf/Model-Q4_K_M-00001-of-00002.gguf")
    wait(item)
    assert item.status == "completed", item.error
    assert split_repo.downloads == []
    assert "沿用既有分片 2/2" in manager.get()["log"]


def test_split_set_needs_room_for_the_parts_and_the_merged_copy(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, split_repo.merged)
    total = len(split_repo.remote["gguf/Model-Q4_K_M-00001-of-00002.gguf"]) + len(
        split_repo.remote["gguf/Model-Q4_K_M-00002-of-00002.gguf"]
    )
    # Room for the set once, not twice.
    monkeypatch.setattr(
        "app.ollama_import.shutil.disk_usage", lambda path: SimpleNamespace(free=int(total * 1.5))
    )
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    item = start(manager, "gguf/Model-Q4_K_M-00001-of-00002.gguf")
    wait(item)

    assert item.status == "failed"
    assert "空間不足" in item.error and "2 個分片" in item.error and "目前只有" in item.error
    assert split_repo.downloads == []


def test_split_set_is_refused_without_a_runnable_merge_tool(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    tool = install_split_tool(tmp_path, monkeypatch, split_repo.merged)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    assert manager.gguf_split_available()

    tool.chmod(0o644)
    assert not manager.gguf_split_available()
    with pytest.raises(RuntimeError, match="重建"):
        start(manager, "gguf/Model-Q4_K_M-00001-of-00002.gguf")
    tool.unlink()
    assert not manager.gguf_split_available()
    assert manager.current is None and split_repo.downloads == []


def test_split_set_whose_first_part_is_an_adapter_stops_after_that_part(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    install_split_tool(tmp_path, monkeypatch, split_repo.merged)
    split_repo.remote["gguf/Model-Q4_K_M-00001-of-00002.gguf"] = model_gguf("adapter", split_count=2)
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    item = start(manager, "gguf/Model-Q4_K_M-00001-of-00002.gguf")
    wait(item)

    assert item.status == "failed" and "adapter" in item.error
    assert split_repo.downloads == ["gguf/Model-Q4_K_M-00001-of-00002.gguf"]
    assert not (tmp_path / "outputs" / ".gguf" / "org--model").exists()
    assert FakeOllama.uploaded == []


def test_projector_is_refused_by_its_header_after_download(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    # The dropdown labels it, but it stays selectable; the server decides.
    item = start(manager, "mmproj-F16.gguf")
    wait(item)

    assert item.status == "failed" and "projector" in item.error
    assert split_repo.downloads == ["mmproj-F16.gguf"]
    assert not (tmp_path / "outputs" / ".gguf" / "org--model").exists()
    assert FakeOllama.uploaded == []


def test_a_model_named_like_a_projector_still_imports(split_repo, monkeypatch):
    tmp_path = split_repo.tmp_path
    split_repo.remote["mmproj-F16.gguf"] = model_gguf("model")
    monkeypatch.setattr(
        "app.ollama_import.HfApi",
        fake_api([(name, len(data)) for name, data in split_repo.remote.items()]),
    )
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")

    item = start(manager, "mmproj-F16.gguf")
    wait(item)

    assert item.status == "completed", item.error
    assert [name for name, _ in FakeOllama.uploaded] == ["mmproj-F16.gguf"]


# --- endpoints ------------------------------------------------------------------


def test_endpoints_list_entries_and_map_listing_failures(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    import app.main as main_module

    calls: list = []
    monkeypatch.setattr("app.ollama_import.HfApi", fake_api(REFERENCE_REPO, calls))
    # Never the real stored token from a test.
    monkeypatch.setattr(main_module, "hf_token_store", SimpleNamespace(get=lambda: None))
    manager = OllamaImportManager(tmp_path / "outputs", tmp_path / "data")
    monkeypatch.setattr(main_module, "ollama_manager", manager)
    client = TestClient(main_module.app)

    files = client.get("/api/hf/gguf/files", params={"repo_id": "org/model"}).json()["files"]
    assert len(files) == 14 and files[0]["part_count"] == 2 and files[-1]["kind"] == "adapter"

    refused = client.post(
        "/api/ollama/import/hf",
        json={"repo_id": "org/model", "model_name": "m:latest", "base_url": "http://ollama:11434"},
    )
    assert refused.status_code == 400 and "bf16/" in refused.json()["detail"]
    assert manager.current is None

    class BrokenApi:
        def model_info(self, *args, **kwargs):
            raise OSError("network down")

    monkeypatch.setattr("app.ollama_import.HfApi", BrokenApi)
    failed = client.post(
        "/api/ollama/import/hf",
        json={"repo_id": "org/model", "model_name": "m:latest", "base_url": "http://ollama:11434",
              "gguf_file": "m-Q4_K_M.gguf"},
    )
    assert failed.status_code == 502 and "network down" in failed.json()["detail"]

    # The UI learns whether split sets can be merged from /api/system.
    monkeypatch.setattr(main_module.subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(OllamaImportManager, "gguf_split_available", lambda self: True)
    assert client.get("/api/system").json()["gguf_split_available"] is True
