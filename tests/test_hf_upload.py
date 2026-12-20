# SPDX-License-Identifier: AGPL-3.0-or-later
"""Uploading a stored model to Hugging Face (app/hf_upload.py), with fakes only.

No test talks to Hugging Face: the Hub API is a fake object, and the child
process is either the real module driven in-process with a fake API, or a
small fake script that prints the child's events.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.hf_upload import (
    EVENT_PREFIX,
    HFUploadError,
    HFUploadManager,
    HFUploadRequest,
    HFUploadStartRequest,
    ProgressHook,
    child_main,
    custom_code_files,
    generate_card,
    hub_error,
    plan_groups,
    repo_id_error,
    run_upload,
    scan_gguf,
    scan_output,
    scrub,
)

TOKEN = "hf_FakeTokenForTestsOnly1234567890"
USER = "your-name"


# ---------------------------------------------------------------- fixtures


class RepositoryNotFoundError(Exception):
    """Named like huggingface_hub's, which is all the manager looks at."""


class HTTPFailure(Exception):
    def __init__(self, status: int, message: str = "failure") -> None:
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status)


class ConnectError(Exception):
    """Named like httpx's connection error."""


class FakeApi:
    def __init__(self, *, whoami=None, repos=None, whoami_error=None, repo_error=None):
        self.whoami_info = whoami or {
            "name": USER,
            "orgs": [{"name": "your-org", "roleInOrg": "write"}, {"name": "read-org", "roleInOrg": "read"}],
            "auth": {"accessToken": {"role": "write"}},
            "isPro": False,
        }
        # repo_id -> (private, [files])
        self.repos = dict(repos or {})
        self.whoami_error = whoami_error
        self.repo_error = repo_error
        self.calls: list[tuple] = []
        self.tokens: list[str] = []

    def factory(self, token):
        self.tokens.append(token)
        return self

    def whoami(self):
        self.calls.append(("whoami",))
        if self.whoami_error:
            raise self.whoami_error
        return self.whoami_info

    def repo_info(self, repo_id, repo_type="model"):
        self.calls.append(("repo_info", repo_id))
        if self.repo_error:
            raise self.repo_error
        if repo_id not in self.repos:
            raise RepositoryNotFoundError(repo_id)
        private, files = self.repos[repo_id]
        return SimpleNamespace(private=private, siblings=[SimpleNamespace(rfilename=name) for name in files])

    # The child's side.
    def _validate_yaml(self, content, repo_type=None):
        self.calls.append(("validate_yaml", content[:20]))

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        self.calls.append(("create_repo", repo_id, private, exist_ok))
        self.repos.setdefault(repo_id, (private, []))

    def upload_folder(self, repo_id, repo_type, folder_path, commit_message):
        files = sorted(
            path.relative_to(folder_path).as_posix() for path in Path(folder_path).rglob("*") if path.is_file()
        )
        self.calls.append(("upload_folder", repo_id, commit_message, files))
        private, existing = self.repos.setdefault(repo_id, (True, []))
        self.repos[repo_id] = (private, sorted(set(existing) | set(files)))
        return SimpleNamespace(commit_url=f"https://huggingface.co/{repo_id}/commit/{len(self.calls):040d}")

    def list_repo_files(self, repo_id, repo_type):
        return list(self.repos.get(repo_id, (True, []))[1])

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        deleted = [operation.path_in_repo for operation in operations]
        self.calls.append(("create_commit", repo_id, commit_message, deleted))
        return SimpleNamespace(commit_url=f"https://huggingface.co/{repo_id}/commit/{'d' * 40}")


def write(path: Path, content: bytes | str = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    else:
        path.write_bytes(content)
    return path


def make_model(directory: Path, readme: str | None = None) -> Path:
    write(directory / "model-00001-of-00002.safetensors", b"a" * 300)
    write(directory / "model-00002-of-00002.safetensors", b"b" * 200)
    write(
        directory / "model.safetensors.index.json",
        json.dumps({"weight_map": {"x": "model-00001-of-00002.safetensors", "y": "model-00002-of-00002.safetensors"}}),
    )
    write(directory / "config.json", json.dumps({"architectures": ["LlamaForCausalLM"]}))
    write(directory / "generation_config.json", "{}")
    write(directory / "tokenizer.json", "{}")
    write(directory / "tokenizer_config.json", "{}")
    write(directory / "chat_template.jinja", "{{ messages }}")
    if readme is not None:
        write(directory / "README.md", readme)
    return directory


def add_junk(directory: Path) -> None:
    write(directory / ".cache" / "huggingface" / "download" / "x.metadata", "meta")
    write(directory / ".hidden.json", "{}")
    write(directory / "training_args.bin", b"pickle")
    write(directory / "checkpoint-10" / "model.safetensors", b"old")
    write(directory / "runs" / "events.out", b"log")
    write(directory / "notes.txt", "notes")
    write(directory / "stray_script.py", "print('hi')")
    write(directory / "model.gguf", b"gguf")
    write(directory / "model.safetensors.partial", b"partial")
    write(directory / "figures" / "chart.png", b"png")
    (directory / "linked.json").symlink_to(directory / "config.json")


def make_manager(tmp_path: Path, api: FakeApi, **options) -> HFUploadManager:
    outputs = tmp_path / "outputs"
    data = tmp_path / "data"
    outputs.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True)
    options.setdefault("base_card", lambda base: None)
    return HFUploadManager(outputs, data, api_factory=api.factory, **options)


def request(**values) -> HFUploadRequest:
    values.setdefault("source", "output")
    values.setdefault("output_name", "model-a")
    values.setdefault("repo_id", f"{USER}/model-a")
    return HFUploadRequest(**values)


def codes(plan) -> list[str]:
    return [warning["code"] for warning in plan.public["warnings"]]


def tree_digest(directory: Path) -> dict:
    return {
        path.relative_to(directory).as_posix(): (
            "link" if path.is_symlink() else hashlib.sha256(path.read_bytes()).hexdigest(),
            path.lstat().st_mtime_ns,
        )
        for path in sorted(directory.rglob("*"))
        if path.is_file() or path.is_symlink()
    }


# ---------------------------------------------------------------- allow-list


def test_scan_output_sends_only_the_files_a_model_needs(tmp_path):
    model = make_model(tmp_path / "model-a", readme="# card\n")
    add_junk(model)
    write(model / "LICENSE", "license text")
    write(model / "tokenizer-compat" / "tokenizer.json", "{}")

    files, skipped = scan_output(model)

    assert [item["path"] for item in files] == [
        "LICENSE",
        "README.md",
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "tokenizer-compat/tokenizer.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    kinds = {item["path"]: item["kind"] for item in files}
    assert kinds["model.safetensors.index.json"] == "index"
    assert kinds["README.md"] == "card" and kinds["LICENSE"] == "license"
    reasons = {item["path"]: item["reason"] for item in skipped}
    assert set(reasons) == {
        ".cache/", ".hidden.json", "training_args.bin", "checkpoint-10/", "runs/", "notes.txt",
        "stray_script.py", "model.gguf", "model.safetensors.partial", "figures/chart.png", "linked.json",
    }
    assert "pickle" in reasons["training_args.bin"]
    assert "符號連結" in reasons["linked.json"]
    assert "GGUF" in reasons["model.gguf"]
    assert files[0]["size"] == len("license text")


def test_custom_code_follows_auto_map_and_relative_imports(tmp_path):
    model = make_model(tmp_path / "model-a")
    write(
        model / "config.json",
        json.dumps({"auto_map": {"AutoConfig": "configuration_x.XConfig", "AutoModel": "modeling_x.XModel",
                                 "AutoTokenizer": ["other/repo--tokenization_y.Y", None]}}),
    )
    write(model / "configuration_x.py", "class XConfig: pass\n")
    write(model / "modeling_x.py", "from .configuration_x import XConfig\nfrom .layers.attention import A\n")
    write(model / "layers" / "attention.py", "import torch\n")
    write(model / "unrelated.py", "print('not needed')\n")

    assert custom_code_files(model) == {"configuration_x.py", "modeling_x.py", "layers/attention.py"}
    files, skipped = scan_output(model)
    code = [item["path"] for item in files if item["kind"] == "code"]
    assert code == ["configuration_x.py", "layers/attention.py", "modeling_x.py"]
    assert any(item["path"] == "unrelated.py" for item in skipped)


def test_a_projector_of_either_float_type_is_labelled_as_one():
    from app.hf_upload import _gguf_type

    assert _gguf_type("model-a-mmproj-F16.gguf", "model-a") == ("vision projector (mmproj), F16", True)
    # Muse Glimmer 1.5's is written in f32, and must not read as an unquantized model.
    assert _gguf_type("model-a-mmproj-F32.gguf", "model-a") == ("vision projector (mmproj), F32", True)
    assert _gguf_type("model-a-F32.gguf", "model-a") == ("F32 (not quantized)", True)


def test_scan_gguf_leaves_out_hidden_merges_and_partial_files(tmp_path):
    folder = tmp_path / "gguf"
    write(folder / "model-a-Q4_K_M.gguf", b"q" * 10)
    write(folder / "model-a-mmproj-F16.gguf", b"p" * 5)
    write(folder / "sub" / "extra-Q8_0.gguf", b"e" * 3)
    write(folder / ".merged" / "set-of-2" / "set.gguf", b"m")
    write(folder / "model-a-BF16.gguf.partial", b"partial")
    write(folder / "empty.gguf", b"")

    listing = scan_gguf(folder)

    assert [(item["path"], item["kind"]) for item in listing] == [
        ("model-a-Q4_K_M.gguf", "model"),
        ("model-a-mmproj-F16.gguf", "projector"),
        ("sub/extra-Q8_0.gguf", "model"),
    ]


def test_sources_lists_models_adapters_and_their_gguf_files(tmp_path):
    manager = make_manager(tmp_path, FakeApi())
    outputs = manager.output_dir
    make_model(outputs / "model-a", readme="# card")
    adapter = outputs / "adapter-b"
    write(adapter / "adapter_config.json", json.dumps({"base_model_name_or_path": "org/base-model"}))
    write(adapter / "adapter_model.safetensors", b"w" * 50)
    write(outputs / "incomplete" / "config.json", "{}")
    write(outputs / ".merge-123" / "model.safetensors", b"x")
    write(outputs / ".gguf" / "model-a" / "model-a-Q4_K_M.gguf", b"q" * 7)
    write(outputs / ".gguf" / "org--repo" / "repo-Q8_0.gguf", b"r" * 9)

    sources = manager.sources()

    assert [(item["name"], item["type"], item["has_card"]) for item in sources["outputs"]] == [
        ("adapter-b", "adapter", False),
        ("model-a", "model", True),
    ]
    model = sources["outputs"][1]
    assert model["gguf"] == [{"path": "model-a-Q4_K_M.gguf", "size": 7, "kind": "model"}]
    assert model["file_count"] == 9 and model["size"] == sum(
        (outputs / "model-a" / name).stat().st_size for name in os.listdir(outputs / "model-a")
    )
    assert sources["gguf_only"] == [{"name": "org--repo", "gguf": [{"path": "repo-Q8_0.gguf", "size": 9, "kind": "model"}]}]


def test_plan_groups_commit_weights_in_parts_and_the_small_files_last():
    files = [
        {"path": "a.safetensors", "size": 6, "kind": "weights"},
        {"path": "b.safetensors", "size": 6, "kind": "weights"},
        {"path": "c.safetensors", "size": 3, "kind": "weights"},
        {"path": "config.json", "size": 1, "kind": "config"},
        {"path": "model.safetensors.index.json", "size": 1, "kind": "index"},
    ]
    groups = plan_groups(files, target=10)
    assert [[item["path"] for item in group] for group in groups] == [
        ["a.safetensors", "b.safetensors"],
        ["c.safetensors"],
        ["config.json", "model.safetensors.index.json"],
    ]
    # Small uploads are one commit.
    assert len(plan_groups(files, target=100)) == 1


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "repo_id",
    ["noslash", "a/b/c", "-bad/name", "your-name/bad-", "your-name/a--b", "your-name/a..b",
     "your-name/model.git", "your name/model", "your-name/" + "m" * 90],
)
def test_repo_id_errors(repo_id):
    assert repo_id_error(repo_id)


def test_repo_id_accepts_usual_names():
    assert repo_id_error("your-name/model-name") is None
    assert repo_id_error("your-org/Model_v1.5-GGUF") is None


def test_request_validation_and_token_privacy():
    with pytest.raises(ValidationError):
        request(card_base_model="/models/local")
    with pytest.raises(ValidationError):
        request(output_name="../x")
    with pytest.raises(ValidationError):
        request(source="other")
    parsed = request(gguf_files=[" a.gguf ", "a.gguf", "b.gguf"], hf_token=f"  {TOKEN} ", card_base_model="")
    assert parsed.gguf_files == ["a.gguf", "b.gguf"]
    assert parsed.hf_token == TOKEN and parsed.card_base_model == ""
    assert "hf_token" not in parsed.model_dump() and TOKEN not in repr(parsed)
    assert request(hf_token="   ").hf_token is None
    with pytest.raises(ValidationError):
        HFUploadStartRequest(source="output", output_name="m", repo_id=f"{USER}/m", plan_digest="nothex")


def test_plan_refuses_without_token_and_with_a_bad_repo_id(tmp_path):
    api = FakeApi()
    manager = make_manager(tmp_path, api)
    make_model(manager.output_dir / "model-a")
    with pytest.raises(HFUploadError) as caught:
        manager.plan(request(), None)
    assert (caught.value.status, caught.value.code) == (400, "no_token")
    with pytest.raises(HFUploadError) as caught:
        manager.plan(request(repo_id="your-name/a--b"), TOKEN)
    assert caught.value.code == "invalid_repo_id"
    assert api.calls == []  # neither reached Hugging Face


@pytest.mark.parametrize(
    ("api", "repo_id", "status", "code"),
    [
        (FakeApi(whoami_error=HTTPFailure(401)), f"{USER}/model-a", 403, "token_invalid"),
        (FakeApi(whoami_error=ConnectError("dns")), f"{USER}/model-a", 502, "network"),
        (FakeApi(whoami_error=HTTPFailure(500, "boom")), f"{USER}/model-a", 502, "hub_error"),
        (FakeApi(), "someone-else/model-a", 403, "namespace_mismatch"),
        (FakeApi(), "read-org/model-a", 403, "token_read_only"),
        (FakeApi(whoami={"name": USER, "orgs": [], "auth": {"accessToken": {"role": "read"}}}),
         f"{USER}/model-a", 403, "token_read_only"),
        (FakeApi(whoami={"name": USER, "orgs": [], "auth": {"accessToken": {"role": "fineGrained", "fineGrained": {
            "scoped": [{"entity": {"type": "user", "name": USER}, "permissions": ["repo.content.read"]}]}}}}),
         f"{USER}/model-a", 403, "token_read_only"),
        (FakeApi(repo_error=HTTPFailure(403, "forbidden")), f"{USER}/model-a", 403, "token_read_only"),
    ],
)
def test_plan_token_and_namespace_errors(tmp_path, api, repo_id, status, code):
    manager = make_manager(tmp_path, api)
    make_model(manager.output_dir / "model-a")
    accepted = []
    with pytest.raises(HFUploadError) as caught:
        manager.plan(request(repo_id=repo_id), TOKEN, lambda: accepted.append(True))
    assert (caught.value.status, caught.value.code) == (status, code)
    assert TOKEN not in caught.value.message
    # A token Hugging Face rejected is never stored.
    assert accepted == ([] if code in ("token_invalid", "network", "hub_error") and api.whoami_error else [True])


def test_fine_grained_token_with_write_on_the_namespace_passes(tmp_path):
    api = FakeApi(whoami={"name": USER, "orgs": [], "auth": {"accessToken": {"role": "fineGrained", "fineGrained": {
        "scoped": [{"entity": {"type": "user", "name": USER}, "permissions": ["repo.write"]}]}}}})
    manager = make_manager(tmp_path, api)
    make_model(manager.output_dir / "model-a")
    plan = manager.plan(request(), TOKEN)
    assert "token_scope_unknown" not in codes(plan)


def test_plan_spells_the_namespace_as_the_account_does(tmp_path):
    manager = make_manager(tmp_path, FakeApi())
    make_model(manager.output_dir / "model-a")
    plan = manager.plan(request(repo_id="YOUR-NAME/model-a"), TOKEN)
    assert plan.public["repo_id"] == f"{USER}/model-a"
    assert plan.public["repo_url"] == f"https://huggingface.co/{USER}/model-a"


def test_plan_refuses_what_is_not_there(tmp_path):
    manager = make_manager(tmp_path, FakeApi())
    make_model(manager.output_dir / "model-a")
    write(manager.output_dir / "only-config" / "config.json", "{}")
    write(manager.output_dir / ".gguf" / "model-a" / "model-a-Q4_K_M.gguf", b"q")
    cases = [
        (request(output_name="missing"), "not_found"),
        (request(output_name="only-config"), "not_found"),
        (request(output_name=".gguf"), "not_found"),
        (request(gguf_files=["model-a-Q4_K_M.gguf"]), "invalid_selection"),
        (request(source="gguf"), "invalid_selection"),
        (request(source="gguf", gguf_files=["other.gguf"]), "not_found"),
        (request(source="gguf", gguf_files=[".merged/x.gguf"]), "not_found"),
        (request(source="gguf", gguf_files=["model-a-Q4_K_M.gguf"], model_card="folder"), "card_missing"),
        (request(model_card="folder"), "card_missing"),
    ]
    for case, code in cases:
        with pytest.raises(HFUploadError) as caught:
            manager.plan(case, TOKEN)
        assert caught.value.code == code, case


# ---------------------------------------------------------------- plans


def test_plan_for_a_new_repo_is_private_with_a_generated_card(tmp_path):
    api = FakeApi()
    manager = make_manager(tmp_path, api, limiter=lambda: {"active": True, "upload_limit_mb_s": 2.5, "route": "x"})
    model = make_model(manager.output_dir / "model-a")
    add_junk(model)
    write(
        manager.records_dir / "jobs" / "job1" / "job.json",
        json.dumps({"status": "completed", "output_directory": "/outputs/model-a", "finished_at": "2026-12-01",
                    "request": {"model": "org/base-model", "export_strategy": "merge"}}),
    )
    before = tree_digest(model)

    plan = manager.plan(request(), TOKEN)
    public = plan.public

    assert public["repo"] == {"exists": False, "private": None, "file_count": None}
    assert public["visibility_after"] == "private" and plan.private is True
    paths = [item["path"] for item in public["files"]]
    assert "README.md" in paths and not any(path.startswith((".", "checkpoint", "runs")) for path in paths)
    card = public["card"]
    assert card["source"] == "generated" and card["base_model"] == "org/base-model"
    assert card["base_model_suggestion"] == "org/base-model"
    text = card["text"]
    assert "base_model: org/base-model" in text and "- heretic" in text
    assert "[Heretic](https://github.com/p-e-w/heretic) (Abliteration modifier)" in text
    assert "model-00001-of-00002.safetensors" in text
    for claim in ("uncensored", "safety", "quality", "better", "jailbreak"):
        assert claim not in text.lower()
    readme = next(item for item in public["files"] if item["path"] == "README.md")
    assert readme["generated"] is True and readme["size"] == len(text.encode())
    assert public["total_bytes"] == sum(item["size"] for item in public["files"])
    assert public["skipped_count"] == 11
    assert public["limiter"] == {"active": True, "upload_limit_mb_s": 2.5}
    assert set(codes(plan)) == {"no_license", "downloaded_model"}
    # The plan is stable, and reading for it changed nothing on disk.
    assert manager.plan(request(), TOKEN).public["digest"] == public["digest"]
    assert tree_digest(model) == before
    # A file changing afterwards changes the digest.
    write(model / "config.json", json.dumps({"architectures": ["Changed"]}))
    assert manager.plan(request(), TOKEN).public["digest"] != public["digest"]


def test_plan_public_new_repo_and_existing_repo_visibility(tmp_path):
    api = FakeApi(repos={f"{USER}/model-a": (False, [".gitattributes", "README.md", "config.json", "old.safetensors"])})
    manager = make_manager(tmp_path, api)
    make_model(manager.output_dir / "model-a", readme="---\nlicense: mit\n---\n# card\n")

    new = manager.plan(request(repo_id=f"{USER}/new-repo", private=False), TOKEN)
    assert new.public["visibility_after"] == "public" and "public_repo" in codes(new)

    existing = manager.plan(request(delete_remote_extras=True), TOKEN)
    public = existing.public
    assert public["repo"] == {"exists": True, "private": False, "file_count": 4}
    assert public["visibility_after"] == "public"
    assert {"public_repo", "visibility_unchanged", "overwrites", "deletes_remote", "card_overwrites_remote"} <= set(
        codes(existing)
    )
    assert "no_license" not in codes(existing)
    assert public["card"]["source"] == "folder" and public["card"]["text"].startswith("---\nlicense: mit")
    assert public["overwrites"] == ["README.md", "config.json"]
    assert public["remote_only"] == ["old.safetensors"]
    # Without the deletion option the plan says nothing would be deleted.
    kept = manager.plan(request(), TOKEN)
    assert "deletes_remote" not in codes(kept) and kept.public["delete_remote_extras"] is False
    assert kept.public["digest"] != public["digest"]


def test_plan_keeps_the_repo_card_when_the_folder_has_none(tmp_path):
    api = FakeApi(repos={f"{USER}/model-a": (True, ["README.md", "LICENSE"])})
    manager = make_manager(tmp_path, api)
    make_model(manager.output_dir / "model-a")
    plan = manager.plan(request(), TOKEN)
    assert plan.public["card"] == {"source": "remote", "text": None, "truncated": False, "base_model": None,
                                   "base_model_suggestion": None}
    assert "README.md" not in [item["path"] for item in plan.public["files"]]
    assert not {"no_card", "no_license", "public_repo"} & set(codes(plan))
    none = manager.plan(request(repo_id=f"{USER}/fresh", model_card="none"), TOKEN)
    assert none.public["card"]["source"] == "none" and "no_card" in codes(none)


def test_a_card_copied_from_the_base_model_is_replaced_by_a_generated_one(tmp_path):
    manager = make_manager(tmp_path, FakeApi(), base_card=None)
    base_card = "---\nlicense: apache-2.0\n---\n# The base model\nBenchmarks: excellent.\n"
    make_model(manager.output_dir / "base-out", readme=base_card)
    make_model(manager.output_dir / "merged", readme=base_card)
    write(
        manager.records_dir / "lora_tasks" / "t1" / "task.json",
        json.dumps({"status": "completed", "operation": "merge", "output_name": "merged",
                    "base_model": "base-out", "lora_name": "my-lora", "finished_at": "2026-12-02"}),
    )

    plan = manager.plan(request(output_name="merged", repo_id=f"{USER}/merged"), TOKEN)

    assert plan.public["card"]["source"] == "generated" and "card_copied_from_base" in codes(plan)
    assert "Benchmarks" not in plan.card_text
    assert "merging the LoRA adapter `my-lora` into the local model `base-out`" in plan.card_text
    # The user can still send the folder's file.
    forced = manager.plan(request(output_name="merged", repo_id=f"{USER}/merged", model_card="folder"), TOKEN)
    assert forced.public["card"]["source"] == "folder" and forced.card_text is None
    assert "card_copied_from_base" in codes(forced)  # still said, without switching


def test_a_merge_card_that_cannot_be_compared_is_kept_with_a_warning(tmp_path):
    manager = make_manager(tmp_path, FakeApi())  # base_card finds nothing
    make_model(manager.output_dir / "merged", readme="# some card\n")
    write(
        manager.records_dir / "lora_tasks" / "t1" / "task.json",
        json.dumps({"status": "completed", "operation": "merge", "output_name": "merged",
                    "base_model": "org/base-model", "finished_at": "2026-12-02"}),
    )
    plan = manager.plan(request(output_name="merged", repo_id=f"{USER}/merged"), TOKEN)
    assert plan.public["card"]["source"] == "folder" and "card_maybe_from_base" in codes(plan)


def test_a_card_naming_a_local_base_model_is_replaced(tmp_path):
    manager = make_manager(tmp_path, FakeApi())
    adapter = manager.output_dir / "adapter-b"
    write(adapter / "adapter_config.json", json.dumps({"base_model_name_or_path": "/models/local-base"}))
    write(adapter / "adapter_model.safetensors", b"w" * 50)
    write(adapter / "README.md", "---\nbase_model: /models/local-base\nlibrary_name: peft\n---\n[More Information Needed]\n")

    plan = manager.plan(request(output_name="adapter-b", repo_id=f"{USER}/adapter-b"), TOKEN)

    assert plan.public["output_type"] == "adapter"
    assert plan.public["card"]["source"] == "generated" and "card_local_base_model" in codes(plan)
    assert "/models/local-base" not in plan.card_text
    assert "library_name: peft" in plan.card_text
    template = manager.plan(request(output_name="adapter-b", repo_id=f"{USER}/adapter-b", model_card="folder"), TOKEN)
    assert {"card_template", "card_local_base_model"} <= set(codes(template))
    assert template.public["card"]["base_model"] == "/models/local-base"


def test_gguf_plan_generates_a_card_pointing_at_the_safetensors_repo(tmp_path):
    manager = make_manager(tmp_path, FakeApi())
    folder = manager.output_dir / ".gguf" / "model-a"
    write(folder / "model-a-Q4_K_M.gguf", b"q" * 40)
    write(folder / "model-a-MTP-Q8_0.gguf", b"m" * 60)
    write(folder / "model-a-mmproj-F16.gguf", b"p" * 20)
    write(
        manager.tasks_dir / "old" / "task.json",
        json.dumps({"status": "completed", "source": "output", "output_name": "model-a",
                    "repo_id": f"{USER}/model-a", "finished_at": "2026-12-03"}),
    )
    selection = ["model-a-mmproj-F16.gguf", "model-a-Q4_K_M.gguf", "model-a-MTP-Q8_0.gguf"]

    plan = manager.plan(request(source="gguf", gguf_files=selection, repo_id=f"{USER}/model-a-GGUF"), TOKEN)

    public = plan.public
    assert public["output_type"] == "gguf"
    assert [item["path"] for item in public["files"]] == ["README.md", *sorted(selection)]
    assert public["card"]["base_model"] == f"{USER}/model-a"
    text = plan.card_text
    assert "- gguf" in text and "quantized with `llama-quantize`" in text
    assert "| Q4_K_M |" in text and "Q8_0, with the MTP head" in text and "vision projector (mmproj), F16" in text
    custom = manager.plan(
        request(source="gguf", gguf_files=selection[:1], repo_id=f"{USER}/model-a-GGUF", card_base_model=""), TOKEN
    )
    assert "base_model" not in custom.card_text


def test_plan_refuses_files_above_the_hub_limit(tmp_path, monkeypatch):
    import app.hf_upload as module

    monkeypatch.setattr(module, "MAX_FILE_BYTES", 250)
    monkeypatch.setattr(module, "RECOMMENDED_FILE_BYTES", 150)
    manager = make_manager(tmp_path, FakeApi())
    make_model(manager.output_dir / "model-a")
    with pytest.raises(HFUploadError) as caught:
        manager.plan(request(), TOKEN)
    assert caught.value.code == "file_too_large"


def test_plan_warns_about_the_free_private_quota(tmp_path, monkeypatch):
    import app.hf_upload as module

    monkeypatch.setattr(module, "FREE_PRIVATE_STORAGE_BYTES", 100)
    manager = make_manager(tmp_path, FakeApi())
    make_model(manager.output_dir / "model-a")
    assert "private_quota" in codes(manager.plan(request(), TOKEN))
    assert "private_quota" not in codes(manager.plan(request(repo_id="your-org/model-a"), TOKEN))


def test_plan_refuses_an_output_another_task_is_writing(tmp_path):
    manager = make_manager(tmp_path, FakeApi(), writer_busy=lambda name, source: "此模型正由 LoRA 合併寫入，無法上傳")
    make_model(manager.output_dir / "model-a")
    with pytest.raises(HFUploadError) as caught:
        manager.plan(request(), TOKEN)
    assert (caught.value.status, caught.value.code) == (409, "output_busy")


def test_generated_card_for_an_unknown_output_states_only_the_files():
    text = generate_card(
        repo_id=f"{USER}/thing", source="output", output_name="thing", output_kind="model",
        files=[{"path": "model.safetensors", "size": 1500, "kind": "weights"}], base_model=None, provenance=None,
    )
    assert text.startswith("---\nlibrary_name: transformers\n---\n\n# thing\n")
    assert "| `model.safetensors` | 1.50 KB |" in text and "Heretic" in text  # only the generator note
    assert "base_model" not in text


# ---------------------------------------------------------------- errors


def test_hub_error_classification_never_shows_the_token():
    assert hub_error(HTTPFailure(401, f"bad {TOKEN}")).code == "token_invalid"
    assert hub_error(HTTPFailure(403)).code == "token_read_only"
    network = hub_error(ConnectError(f"proxy said no for {TOKEN}"), TOKEN)
    assert (network.status, network.code) == (502, "network") and TOKEN not in network.message
    wrapped = RuntimeError("upload failed")
    wrapped.__cause__ = TimeoutError("timed out")
    assert hub_error(wrapped).code == "network"
    assert hub_error(ValueError("Invalid metadata in README.md.\n- base_model is invalid")).code == "card_invalid"
    other = hub_error(HTTPFailure(500, f"server {TOKEN}"), TOKEN)
    assert other.code == "hub_error" and "500" in other.message and TOKEN not in other.message
    assert scrub(f"a {TOKEN} b hf_abcdefghijklmnopqrstu") == "a hf_*** b hf_***"
    vanished = hub_error(FileNotFoundError(2, "No such file or directory", "/stage/part-001/model.safetensors"))
    assert vanished.code == "local_file" and "本機檔案" in vanished.message


# ---------------------------------------------------------------- lifecycle with a fake child

FAKE_CHILD = r'''
import json, os, sys, time
spec_path = sys.argv[sys.argv.index("--spec") + 1]
spec = json.load(open(spec_path, encoding="utf-8"))
report = os.environ["FAKE_CHILD_REPORT"]
staged = {g["dir"]: sorted(os.path.relpath(os.path.join(d, f), g["dir"]) for d, _, fs in os.walk(g["dir"]) for f in fs)
          for g in spec["groups"]}
json.dump({"argv": sys.argv, "token": os.environ.get("HF_TOKEN"), "proxy": os.environ.get("HTTPS_PROXY"),
           "cwd": os.getcwd(), "staged": staged, "progress_bars": os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS"),
           "links": {g["dir"]: [os.path.islink(os.path.join(g["dir"], f)) for f in g["files"]] for g in spec["groups"]}},
          open(report, "w"))
def emit(event, **values):
    print("HFUPLOAD " + json.dumps({"event": event, **values}), flush=True)
mode = os.environ.get("FAKE_CHILD_MODE", "ok")
emit("phase", phase="preparing")
emit("repo", created=not spec["repo_exists"])
print("a library line that mentions " + os.environ["HF_TOKEN"], flush=True)
if mode == "sleep":
    emit("group_start", index=1, count=len(spec["groups"]), files=spec["groups"][0]["files"], bytes=spec["groups"][0]["bytes"])
    time.sleep(60)
if mode == "die":
    sys.exit(3)
if mode == "fail":
    emit("error", code="token_read_only", message="refused for token " + os.environ["HF_TOKEN"])
    sys.exit(1)
for index, group in enumerate(spec["groups"], 1):
    emit("group_start", index=index, count=len(spec["groups"]), files=group["files"], bytes=group["bytes"])
    emit("phase", phase="uploading")
    emit("progress", bytes_completed=group["bytes"] // 2, bytes_transferred=group["bytes"] // 4, files_committed=0)
    emit("group_done", index=index, files=len(group["files"]), commit_url="https://huggingface.co/x/commit/%d" % index)
emit("done", commit_url="https://huggingface.co/x/commit/last")
'''


@pytest.fixture
def child_setup(tmp_path):
    script = write(tmp_path / "fake_child.py", FAKE_CHILD)
    report = tmp_path / "child-report.json"

    def build(mode="ok", proxy="http://127.0.0.1:18080", environ=None, **options):
        api = options.pop("api", None) or FakeApi()
        environment = environ if environ is not None else dict(os.environ)
        environment.update(FAKE_CHILD_MODE=mode, FAKE_CHILD_REPORT=str(report))
        environment.pop("HF_TOKEN", None)
        if environ is None:
            for name in ("HTTPS_PROXY", "https_proxy"):
                environment.pop(name, None)
            if proxy:
                environment["HTTPS_PROXY"] = proxy
            options.setdefault("limiter", lambda: {"active": bool(proxy), "upload_limit_mb_s": 1.0, "route": proxy})
        manager = make_manager(
            tmp_path, api,
            # Read when an upload starts, like the WebUI's os.environ.
            environment=lambda: dict(environment),
            child_command=lambda spec: [sys.executable, "-u", str(script), "--spec", str(spec)],
            group_target=400,
            cancel_timeout=10,
            **options,
        )
        make_model(manager.output_dir / "model-a")
        return manager

    return build, report


def wait_for(manager, statuses=("completed", "failed", "cancelled"), timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        task = manager.get()
        if task and task["status"] in statuses:
            return task
        time.sleep(0.05)
    raise AssertionError(f"upload did not reach {statuses}: {manager.get()}")


def start(manager, **values):
    plan = manager.plan(request(**values), TOKEN)
    return manager.start(HFUploadStartRequest(**request(**values).model_dump(), plan_digest=plan.public["digest"]), TOKEN)


def test_upload_lifecycle_completes_with_the_token_only_in_the_child_environment(child_setup, tmp_path):
    build, report = child_setup
    manager = build()
    model = manager.output_dir / "model-a"
    before = tree_digest(model)

    task = start(manager)
    assert task.status in ("queued", "running")
    done = wait_for(manager)

    assert done["status"] == "completed" and done["phase"] == "completed", done
    assert done["files_committed"] == done["files_total"] == 9
    assert done["bytes_completed"] == done["bytes_total"]
    # 500 bytes of weights against a 400-byte part: both shards in one part, the rest after.
    assert done["group_count"] == 2 and done["group_index"] == 2
    assert done["commit_url"] == "https://huggingface.co/x/commit/last"
    assert done["limited"] is True and done["repo_created"] is True
    child = json.loads(report.read_text())
    # The token reaches the child through its environment and nowhere else.
    assert child["token"] == TOKEN
    assert TOKEN not in json.dumps(child["argv"])
    assert child["proxy"] == "http://127.0.0.1:18080"
    assert child["progress_bars"] == "1"
    assert Path(child["cwd"]) == manager.project_root
    # The child saw only the staged files, as links, the weights first and the rest last.
    staged = list(child["staged"].values())
    assert staged[0] == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    assert sorted(sum(staged, [])) == sorted(
        ["README.md", "chat_template.jinja", "config.json", "generation_config.json",
         "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
         "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"]
    )
    assert "README.md" in staged[-1] and "config.json" in staged[-1]
    links = sum(child["links"].values(), [])
    assert links.count(False) == 1  # the generated README.md is the only real file
    task_dir = manager.tasks_dir / done["id"]
    assert not (task_dir / "stage").exists()
    for path in task_dir.rglob("*"):
        if path.is_file():
            assert TOKEN not in path.read_text(encoding="utf-8", errors="replace"), path
    assert TOKEN not in json.dumps(done)
    assert "a library line that mentions ***" in done["log"]
    assert tree_digest(model) == before


def test_an_upload_inherits_the_limiter_route_only_while_the_limit_is_on(child_setup, tmp_path):
    from app.transfer_limit import NetworkLimitSettings, TransferLimitService

    build, report = child_setup
    environ = {
        name: value for name, value in os.environ.items()
        if name not in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
    }
    service = TransferLimitService(tmp_path / "network_limit.json", environ=environ, on_route_change=lambda: None, port=0)

    def limiter():  # what app.main.hf_upload_limiter reads
        status = service.status()
        return {"active": status["active"], "upload_limit_mb_s": status["upload_limit_mb_s"], "route": status["proxy_url"]}

    try:
        service.update(NetworkLimitSettings(enabled=True, upload_limit_mb_s=1.5))
        manager = build(environ=environ, limiter=limiter)
        assert manager.plan(request(), TOKEN).public["limiter"] == {"active": True, "upload_limit_mb_s": 1.5}
        start(manager)
        done = wait_for(manager)
        assert done["status"] == "completed" and done["limited"] is True
        assert json.loads(report.read_text())["proxy"] == service.proxy.url

        # Switched off: the next upload starts without the route.
        service.update(NetworkLimitSettings(enabled=False, upload_limit_mb_s=1.5))
        start(manager)
        done = wait_for(manager)
        assert done["status"] == "completed" and done["limited"] is False
        assert json.loads(report.read_text())["proxy"] is None
    finally:
        if service.proxy is not None:
            service.proxy.stop()


def test_main_wiring_of_the_limiter_and_the_writers(monkeypatch):
    import app.main as main_module

    monkeypatch.setattr(main_module, "transfer_limit", SimpleNamespace(status=lambda: {
        "active": True, "upload_limit_mb_s": 3.0, "proxy_url": "http://127.0.0.1:18080", "enabled": True,
    }))
    assert main_module.hf_upload_limiter() == {
        "active": True, "upload_limit_mb_s": 3.0, "route": "http://127.0.0.1:18080",
    }
    monkeypatch.setattr(main_module, "manager", SimpleNamespace(output_in_use=lambda name: name == "job-out"))
    monkeypatch.setattr(main_module, "lora_manager", SimpleNamespace(
        current=SimpleNamespace(status="running", operation="merge", output_name="merged")))
    monkeypatch.setattr(main_module, "ollama_manager", SimpleNamespace(
        current=SimpleNamespace(status="running", output_name="converting", repo_id=None, gguf_file=None)))
    busy = main_module.hf_upload_writer_busy
    assert "Heretic" in busy("job-out", "output")
    assert "LoRA" in busy("merged", "output")
    assert "GGUF" in busy("converting", "gguf")
    assert busy("converting", "output") is None  # the conversion only reads the Safetensors
    assert busy("other", "gguf") is None
    main_module.ollama_manager.current = SimpleNamespace(
        status="running", output_name="org--repo", repo_id="org/repo", gguf_file=None)
    assert "下載" in busy("org--repo", "output")


def test_upload_failure_reports_the_child_error_without_the_token(child_setup):
    build, _ = child_setup
    manager = build(mode="fail")
    start(manager)
    done = wait_for(manager)
    assert done["status"] == "failed" and done["error_code"] == "token_read_only"
    assert "refused for token ***" in done["error"] and TOKEN not in json.dumps(done)


def test_a_child_that_dies_without_a_reason_fails_the_task(child_setup):
    build, _ = child_setup
    manager = build(mode="die", proxy=None)
    start(manager)
    done = wait_for(manager)
    assert done["status"] == "failed" and done["error_code"] == "failed" and "3" in done["error"]
    assert done["limited"] is False


def test_cancel_stops_the_child_and_allows_the_next_upload(child_setup):
    build, _ = child_setup
    manager = build(mode="sleep")
    start(manager)
    deadline = time.monotonic() + 30
    while manager.get()["group_index"] != 1:
        assert time.monotonic() < deadline, manager.get()
        time.sleep(0.05)
    process = manager.process
    with pytest.raises(HFUploadError) as caught:
        start(manager)
    assert (caught.value.status, caught.value.code) == (409, "busy")
    assert manager.reading("model-a") and manager.reading("model-a", "output") and not manager.reading("model-a", "gguf")

    cancelled = manager.cancel()

    assert cancelled["status"] == "cancelled" and cancelled["error_code"] == "cancelled"
    assert process.poll() is not None
    done = wait_for(manager, ("cancelled",))
    assert done["status"] == "cancelled"
    deadline = time.monotonic() + 10
    while manager.process is not None:  # the runner thread finishes up
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert not manager.reading("model-a")
    with pytest.raises(HFUploadError) as caught:
        manager.cancel()
    assert caught.value.code == "no_task"


def test_start_refuses_a_changed_plan_and_a_busy_output(child_setup):
    build, _ = child_setup
    manager = build()
    plan = manager.plan(request(), TOKEN)
    write(manager.output_dir / "model-a" / "tokenizer.json", '{"changed": true}')
    with pytest.raises(HFUploadError) as caught:
        manager.start(HFUploadStartRequest(**request().model_dump(), plan_digest=plan.public["digest"]), TOKEN)
    assert (caught.value.status, caught.value.code) == (409, "plan_changed")
    assert manager.get() is None

    busy = build(writer_busy=lambda name, source: "此模型正由 Heretic 任務寫入，無法上傳")
    with pytest.raises(HFUploadError) as caught:
        busy.start(HFUploadStartRequest(**request().model_dump(), plan_digest="0" * 64), TOKEN)
    assert caught.value.code == "output_busy"


def test_the_child_is_started_without_the_token_on_its_command_line(tmp_path):
    started = {}

    class FakeProcess:
        pid = 999999
        stdout = iter([EVENT_PREFIX + json.dumps({"event": "done", "commit_url": None}) + "\n"])

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    def popen(argv, **options):
        started.update(argv=argv, **options)
        return FakeProcess()

    manager = make_manager(
        tmp_path, FakeApi(), popen=popen,
        environment=lambda: {"PATH": "/usr/bin", "HTTPS_PROXY": "http://127.0.0.1:18080", "HF_TOKEN": "stale"},
        limiter=lambda: {"active": True, "upload_limit_mb_s": None, "route": "http://127.0.0.1:18080"},
    )
    make_model(manager.output_dir / "model-a")
    start(manager)
    done = wait_for(manager)

    assert done["status"] == "completed"
    assert started["argv"][1:4] == ["-u", "-m", "app.hf_upload"] and started["argv"][4] == "--spec"
    assert TOKEN not in " ".join(started["argv"])
    env = started["env"]
    assert env["HF_TOKEN"] == env["HUGGING_FACE_HUB_TOKEN"] == TOKEN
    assert env["HTTPS_PROXY"] == "http://127.0.0.1:18080" and env["PATH"] == "/usr/bin"
    assert started["start_new_session"] is True and started["stdin"] is not None
    spec = json.loads(Path(started["argv"][5]).read_text())
    assert TOKEN not in json.dumps(spec) and spec["repo_id"] == f"{USER}/model-a" and spec["private"] is True


def test_an_interrupted_upload_is_failed_after_a_restart(tmp_path):
    data = tmp_path / "data"
    write(
        data / "hf_uploads" / "abc" / "task.json",
        json.dumps({"id": "abc", "status": "running", "source": "output", "output_name": "m",
                    "repo_id": f"{USER}/m", "repo_url": "u", "private": True, "created_at": "t"}),
    )
    stage = write(data / "hf_uploads" / "abc" / "stage" / "part-001" / "README.md", "# card").parent.parent
    manager = make_manager(tmp_path, FakeApi())
    task = manager.get()
    assert task["status"] == "failed" and "重啟" in task["error"]
    assert not stage.exists()
    assert not manager.reading("m")


# ---------------------------------------------------------------- the child itself


def test_run_upload_creates_the_repo_uploads_each_part_and_deletes_extras(tmp_path):
    api = FakeApi(repos={})
    events = []
    part1 = write(tmp_path / "stage" / "part-001" / "a.safetensors", b"a").parent
    part2 = write(tmp_path / "stage" / "part-002" / "config.json", "{}").parent
    write(part2 / "README.md", "# card")
    spec = {
        "repo_id": f"{USER}/model-a", "repo_exists": False, "private": True, "label": "model-a",
        "groups": [{"dir": str(part1), "files": ["a.safetensors"], "bytes": 1},
                   {"dir": str(part2), "files": ["README.md", "config.json"], "bytes": 8}],
        "card": str(part2 / "README.md"), "delete_remote_extras": True,
        "keep": ["a.safetensors", "README.md", "config.json"],
    }

    def emit(event, **values):
        events.append((event, values))

    # The repo gains a stale file between creation and the end.
    original = api.upload_folder

    def upload_folder(**kwargs):
        result = original(**kwargs)
        private, files = api.repos[kwargs["repo_id"]]
        api.repos[kwargs["repo_id"]] = (private, sorted(set(files) | {"stale.bin", ".gitattributes"}))
        return result

    api.upload_folder = upload_folder
    run_upload(spec, api, emit)

    calls = [call[0] for call in api.calls]
    assert calls == ["validate_yaml", "create_repo", "upload_folder", "upload_folder", "create_commit"]
    assert api.calls[1] == ("create_repo", f"{USER}/model-a", True, True)
    assert api.calls[2][2:] == ("Upload model-a (part 1/2)", ["a.safetensors"])
    assert api.calls[3][2:] == ("Upload model-a (part 2/2)", ["README.md", "config.json"])
    assert api.calls[4][3] == ["stale.bin"]
    names = [event for event, _ in events]
    assert names[:2] == ["phase", "log"] and names[-2:] == ["deleted", "done"]
    done = [values for event, values in events if event == "group_done"]
    assert [(item["index"], item["files"]) for item in done] == [(1, 1), (2, 2)]
    assert all(item["commit_url"].startswith(f"https://huggingface.co/{USER}/model-a/commit/") for item in done)
    assert dict(events)["deleted"] == {"count": 1}


def test_run_upload_into_an_existing_repo_creates_nothing(tmp_path):
    api = FakeApi(repos={f"{USER}/model-a": (False, [])})
    part = write(tmp_path / "part-001" / "a.safetensors", b"a").parent
    spec = {"repo_id": f"{USER}/model-a", "repo_exists": True, "private": True, "label": "model-a",
            "groups": [{"dir": str(part), "files": ["a.safetensors"], "bytes": 1}], "card": None,
            "delete_remote_extras": False, "keep": ["a.safetensors"]}
    run_upload(spec, api, lambda *args, **kwargs: None)
    assert [call[0] for call in api.calls] == ["upload_folder"]
    assert api.calls[0][2] == "Upload model-a"


@pytest.fixture
def restore_sigterm():
    previous = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, previous)


def child_events(capsys) -> list[dict]:
    return [
        json.loads(line[len(EVENT_PREFIX):])
        for line in capsys.readouterr().out.splitlines()
        if line.startswith(EVENT_PREFIX)
    ]


def test_child_main_reports_errors_and_cancels_without_the_token(tmp_path, monkeypatch, capsys, restore_sigterm):
    part = write(tmp_path / "part-001" / "a.safetensors", b"a").parent
    spec = write(tmp_path / "spec.json", json.dumps(
        {"repo_id": f"{USER}/model-a", "repo_exists": True, "private": True, "label": "model-a",
         "groups": [{"dir": str(part), "files": ["a.safetensors"], "bytes": 1}], "card": None,
         "delete_remote_extras": False, "keep": ["a.safetensors"]}))

    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert child_main(["--spec", str(spec)], api_factory=lambda token: FakeApi()) == 1
    assert child_events(capsys)[-1]["code"] == "no_token"

    monkeypatch.setenv("HF_TOKEN", TOKEN)

    class Failing(FakeApi):
        def upload_folder(self, **kwargs):
            raise HTTPFailure(401, f"Unauthorized for {TOKEN}")

    assert child_main(["--spec", str(spec)], api_factory=lambda token: Failing()) == 1
    output = capsys.readouterr().out
    assert TOKEN not in output
    last = json.loads(output.splitlines()[-1][len(EVENT_PREFIX):])
    assert last["event"] == "error" and last["code"] == "token_invalid"

    class Interrupted(FakeApi):
        def upload_folder(self, **kwargs):
            raise KeyboardInterrupt

    assert child_main(["--spec", str(spec)], api_factory=lambda token: Interrupted()) == 130
    assert child_events(capsys)[-1] == {"event": "cancelled"}

    seen = []
    assert child_main(["--spec", str(spec)], api_factory=lambda token: seen.append(token) or FakeApi()) == 0
    assert seen == [TOKEN] and child_events(capsys)[-1]["event"] == "done"


def test_progress_hook_reports_the_pipeline_counters():
    class FakeLiveDisplay:
        def __init__(self, total_files, enabled=True):
            self._total = total_files
            self._active = False
            self._tty = enabled
            self._prepared = 0
            self._xet_done = set()
            self._xet_bytes = 0
            self._committed = 0

        def new_xet_callback(self):
            if not self._active:
                return None

            def callback(group_report, item_reports):
                self._xet_bytes = group_report.total_transfer_bytes_completed

            return callback

    module = SimpleNamespace(_LiveDisplay=FakeLiveDisplay)
    events = []
    hook = ProgressHook(lambda event, **values: events.append((event, values)), interval=0.01)
    assert hook.install(module) is True
    hook.group = 2
    display = module._LiveDisplay(total_files=3, enabled=True)
    assert display._tty is False
    display.start()
    callback = display.new_xet_callback()
    callback(SimpleNamespace(total_bytes_completed=100, total_transfer_bytes_completed=40), {})
    callback(SimpleNamespace(total_bytes_completed=250, total_transfer_bytes_completed=90), {})
    display._committed = 1
    display.close()

    event, values = events[-1]
    assert event == "progress"
    assert values == {"group": 2, "bytes_completed": 250, "bytes_transferred": 90, "files_total": 3,
                      "files_checked": 0, "files_uploaded": 0, "files_committed": 1}
    assert ProgressHook(lambda *a, **k: None).install(SimpleNamespace()) is False


# ---------------------------------------------------------------- endpoints


@pytest.fixture
def client(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import app.main as main_module

    stored = {"token": None}
    monkeypatch.setattr(
        main_module, "hf_token_store",
        SimpleNamespace(get=lambda: stored["token"], save=lambda token: stored.update(token=token)),
    )
    api = FakeApi()
    manager = make_manager(tmp_path, api)
    make_model(manager.output_dir / "model-a")
    monkeypatch.setattr(main_module, "hf_upload_manager", manager)
    return TestClient(main_module.app), stored, manager, api


def test_plan_endpoint_errors_carry_a_code_and_a_typed_token_is_stored_once_accepted(client):
    http, stored, manager, api = client
    body = {"source": "output", "output_name": "model-a", "repo_id": f"{USER}/model-a"}

    response = http.post("/api/hf/upload/plan", json=body)
    assert response.status_code == 400 and response.json()["code"] == "no_token"

    api.whoami_error = HTTPFailure(401)
    response = http.post("/api/hf/upload/plan", json={**body, "hf_token": TOKEN})
    assert response.status_code == 403 and response.json()["code"] == "token_invalid"
    assert stored["token"] is None

    api.whoami_error = None
    response = http.post("/api/hf/upload/plan", json={**body, "hf_token": TOKEN})
    assert response.status_code == 200 and stored["token"] == TOKEN
    plan = response.json()
    assert TOKEN not in response.text and plan["visibility_after"] == "private"

    assert http.get("/api/hf/upload").json() is None
    response = http.post("/api/hf/upload/cancel")
    assert response.status_code == 409 and response.json()["code"] == "no_task"
    sources = http.get("/api/hf/upload/sources").json()
    assert sources["token_saved"] is True and sources["outputs"][0]["name"] == "model-a"
    response = http.post("/api/hf/upload", json={**body, "plan_digest": "f" * 64})
    assert response.status_code == 409 and response.json()["code"] == "plan_changed"


def test_outputs_being_uploaded_cannot_be_deleted_or_rewritten(client, monkeypatch):
    http, _, manager, _ = client
    import app.hf_upload as module

    manager.current = module.HFUploadTask(
        id="t", status="running", source="gguf", output_name="model-a", repo_id=f"{USER}/m",
        repo_url="u", private=True, created_at="now",
    )
    response = http.delete("/api/outputs/model-a")
    assert response.status_code == 409 and "上傳到 Hugging Face" in response.json()["detail"]
    response = http.post("/api/ollama/import", json={
        "output_name": "model-a", "model_name": "model-a", "base_url": "http://127.0.0.1:11434",
    })
    assert response.status_code == 409 and "上傳到 Hugging Face" in response.json()["detail"]
    # An upload of the GGUF files does not block deleting a library adapter of the same name.
    assert not manager.reading("model-a", "output")
