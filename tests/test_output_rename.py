"""Renaming a saved model: POST /api/outputs/{name}/rename."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.main as main_module
from app.eval_manager import EvalManager, EvalRun
from app.hf_upload import HFUploadManager, HFUploadTask, output_provenance
from app.lora_manager import LoRAManager, LoRATask
from app.ollama_import import OllamaImport, OllamaImportManager, recorded_merge_base, renamed_gguf_artifacts

OLD = "old-model"
NEW = "new-model"
# Well before any rename a test makes.
FINISHED = "2000-01-01T00:00:00+00:00"
LATER = "2000-06-01T00:00:00+00:00"

# What an import of OLD writes into .gguf/OLD/, and what each becomes.
WEBUI_GGUFS = {
    f"{OLD}-Q4_K_M.gguf": f"{NEW}-Q4_K_M.gguf",
    f"{OLD}-BF16.gguf": f"{NEW}-BF16.gguf",
    f"{OLD}-MTP-Q8_0.gguf": f"{NEW}-MTP-Q8_0.gguf",
    f"{OLD}-mmproj-F16.gguf": f"{NEW}-mmproj-F16.gguf",
}
# Files the WebUI never names after the output, which keep their names.
OTHER_FILES = [
    f"{OLD}-Q5_K_S.gguf",  # not a quantization the import offers
    f"{OLD}-F16.gguf",
    f"{OLD}-extra.gguf",
    f"{OLD}-Q4_K_M.gguf.partial",
    "Org-Model-Q4_K_M.gguf",
    f"sub/{OLD}-Q4_K_M.gguf",
    ".merged/set/set.gguf",
    ".merged/set/set.gguf.merge.json",
]


def write(path: Path, content: bytes | str = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    else:
        path.write_bytes(content)
    return path


def make_model(directory: Path) -> Path:
    write(directory / "model.safetensors", b"weights")
    write(directory / "config.json", json.dumps({"architectures": ["LlamaForCausalLM"]}))
    return directory


def tree(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    outputs = tmp_path / "outputs"
    data = tmp_path / "data"
    (data / "jobs").mkdir(parents=True)
    outputs.mkdir()
    monkeypatch.setattr(main_module, "OUTPUT_DIR", outputs)
    monkeypatch.setattr(main_module, "DATA_DIR", data)
    monkeypatch.setattr(main_module, "JOBS_DIR", data / "jobs")
    jobs = main_module.JobManager()
    monkeypatch.setattr(main_module, "manager", jobs)
    monkeypatch.setattr(main_module, "ollama_manager", OllamaImportManager(outputs, data))
    monkeypatch.setattr(main_module, "lora_manager", LoRAManager(data, outputs))
    monkeypatch.setattr(main_module, "eval_manager", EvalManager(data, outputs, tmp_path / "models"))
    monkeypatch.setattr(
        main_module, "hf_upload_manager", HFUploadManager(outputs, data, base_card=lambda base: None)
    )
    make_model(outputs / OLD)
    return SimpleNamespace(
        client=TestClient(main_module.app),
        outputs=outputs,
        data=data,
        jobs=jobs,
        loras=main_module.lora_manager,
        imports=main_module.ollama_manager,
        evals=main_module.eval_manager,
        uploads=main_module.hf_upload_manager,
    )


def rename(env, old: str = OLD, new: str = NEW):
    return env.client.post(f"/api/outputs/{old}/rename", json={"new_name": new})


def add_job(env, job_id: str, output: str, status: str = "completed", model: str = "org/base",
            finished: str | None = FINISHED, config: bool = False, **values) -> main_module.Job:
    request = main_module.JobRequest(model=model)
    job = main_module.Job(
        id=job_id, status=status, request=request.model_dump(), output_directory=f"/outputs/{output}",
        created_at=FINISHED, finished_at=finished, **values,
    )
    env.jobs.jobs[job_id] = job
    env.jobs._persist(job)
    if config:
        (env.data / "jobs" / job_id / "config.toml").write_text(
            main_module.render_config(request, Path(job.output_directory), job_id), encoding="utf-8"
        )
    return job


def add_merge(env, task_id: str, output: str, base: str, status: str = "completed",
              finished: str = FINISHED) -> LoRATask:
    task = LoRATask(
        id=task_id, operation="merge", status=status, created_at=FINISHED, lora_name="adapter",
        base_model=base, output_name=output, finished_at=finished,
    )
    env.loras._persist(task)
    return task


def add_upload(env, task_id: str, output: str, repo: str, source: str = "output",
               status: str = "completed", finished: str = FINISHED, gguf_files=()) -> HFUploadTask:
    task = HFUploadTask(
        id=task_id, status=status, source=source, output_name=output, repo_id=repo,
        repo_url=f"https://huggingface.co/{repo}", private=True, created_at=FINISHED,
        finished_at=finished, gguf_files=list(gguf_files),
    )
    env.uploads._persist(task, force=True)
    return task


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the rename


def test_a_rename_moves_the_model_its_gguf_folder_and_every_record_keyed_by_it(env):
    gguf = env.outputs / ".gguf" / OLD
    for name in [*WEBUI_GGUFS, *OTHER_FILES]:
        write(gguf / name, name)
    made_it = add_job(env, "job-made-it", OLD)
    # A failed job whose model was this output: a retry runs its config.toml again.
    derived = add_job(env, "job-derived", "derived-abc123", status="failed", model=f"/outputs/{OLD}", config=True)
    unrelated = add_job(env, "job-other", "other-abc123")
    add_merge(env, "merge-made-it", OLD, "Qwen/Base")
    add_merge(env, "merge-on-top", "child", OLD)
    add_merge(env, "merge-other", "other", "other-base")
    add_upload(env, "upload-safetensors", OLD, "me/old-model")
    gguf_upload = add_upload(
        env, "upload-gguf", OLD, "me/old-model-GGUF", source="gguf",
        gguf_files=[f"{OLD}-Q4_K_M.gguf", "Org-Model-Q4_K_M.gguf"],
    )
    env.uploads.current = gguf_upload
    env.loras.current = LoRATask(**read_json(env.data / "lora_tasks" / "merge-on-top" / "task.json"))
    # The managers pick their latest task by the file's modification time.
    record = env.data / "lora_tasks" / "merge-made-it" / "task.json"
    os.utime(record, ns=(1_000_000_000, 1_000_000_000))
    untouched_job = (env.data / "jobs" / "job-other" / "job.json").read_text(encoding="utf-8")

    response = rename(env)

    assert response.status_code == 200, response.text
    assert response.json() == {
        "output_name": OLD, "new_name": NEW, "gguf_renamed": True, "gguf_files_renamed": 4,
        # Two jobs, two merges and two uploads; the config.toml goes with its job.
        "records_updated": 6,
    }
    assert not (env.outputs / OLD).exists()
    assert (env.outputs / NEW / "model.safetensors").read_bytes() == b"weights"
    assert not gguf.exists()
    files = tree(env.outputs / ".gguf" / NEW)
    assert {path: files[path].decode() for path in WEBUI_GGUFS.values()} == {
        new: old for old, new in WEBUI_GGUFS.items()
    }
    assert {path: files[path].decode() for path in OTHER_FILES} == {path: path for path in OTHER_FILES}
    assert sorted(files) == sorted([*WEBUI_GGUFS.values(), *OTHER_FILES])

    # Heretic jobs, in memory and on disk.
    assert made_it.output_directory == f"/outputs/{NEW}" and made_it.output_renamed_at
    stored = read_json(env.data / "jobs" / "job-made-it" / "job.json")
    assert stored["output_directory"] == f"/outputs/{NEW}"
    assert stored["output_renamed_at"] == made_it.output_renamed_at
    assert derived.request["model"] == f"/outputs/{NEW}" and derived.output_renamed_at is None
    assert derived.output_directory == "/outputs/derived-abc123"
    assert read_json(env.data / "jobs" / "job-derived" / "job.json")["request"]["model"] == f"/outputs/{NEW}"
    config = (env.data / "jobs" / "job-derived" / "config.toml").read_text(encoding="utf-8")
    assert f'model = "/outputs/{NEW}"' in config and f"/outputs/{OLD}" not in config
    assert 'save_directory = "/outputs/derived-abc123"' in config
    assert unrelated.output_directory == "/outputs/other-abc123"
    assert (env.data / "jobs" / "job-other" / "job.json").read_text(encoding="utf-8") == untouched_job

    # LoRA merges: the one that wrote it and the one built on it.
    made = read_json(env.data / "lora_tasks" / "merge-made-it" / "task.json")
    assert made["output_name"] == NEW and made["output_renamed_at"] and made["base_model"] == "Qwen/Base"
    on_top = read_json(env.data / "lora_tasks" / "merge-on-top" / "task.json")
    assert on_top["base_model"] == NEW and on_top["output_name"] == "child" and "output_renamed_at" in on_top
    assert on_top["output_renamed_at"] is None
    assert env.loras.current.base_model == NEW
    assert read_json(env.data / "lora_tasks" / "merge-other" / "task.json")["base_model"] == "other-base"
    assert record.stat().st_mtime_ns == 1_000_000_000

    # Hugging Face uploads: the repo suggested for it, and what a retry selects.
    assert env.uploads.uploaded_repo(NEW) == "me/old-model" and env.uploads.uploaded_repo(OLD) is None
    stored = read_json(env.data / "hf_uploads" / "upload-gguf" / "task.json")
    assert stored["output_name"] == NEW
    assert stored["gguf_files"] == [f"{NEW}-Q4_K_M.gguf", "Org-Model-Q4_K_M.gguf"]
    assert env.uploads.current.output_name == NEW
    assert env.uploads.current.gguf_files == stored["gguf_files"]

    # How the model was made is found under its new name.
    assert recorded_merge_base(env.data, NEW) is not None
    assert recorded_merge_base(env.data, "child") == (NEW, "LoRA 合併紀錄")
    assert output_provenance(env.data, NEW) is not None

    assert [output["name"] for output in env.client.get("/api/outputs").json()] == [NEW]


def test_the_records_load_again_after_a_restart(env):
    add_job(env, "job-made-it", OLD)
    add_merge(env, "merge-made-it", OLD, "Qwen/Base")
    add_upload(env, "upload", OLD, "me/old-model")
    # The latest task of each manager is another one, and stays so.
    add_merge(env, "merge-latest", "x", "y")
    add_upload(env, "upload-latest", "x", "me/x")
    for path, seconds in (
        (env.data / "lora_tasks" / "merge-made-it" / "task.json", 1),
        (env.data / "lora_tasks" / "merge-latest" / "task.json", 2),
        (env.data / "hf_uploads" / "upload" / "task.json", 1),
        (env.data / "hf_uploads" / "upload-latest" / "task.json", 2),
    ):
        os.utime(path, (seconds, seconds))

    assert rename(env).status_code == 200

    jobs = main_module.JobManager()
    # The output is where the record says, so the job stays completed.
    assert jobs.jobs["job-made-it"].status == "completed"
    assert jobs.jobs["job-made-it"].output_directory == f"/outputs/{NEW}"
    assert LoRAManager(env.data, env.outputs).current.id == "merge-latest"
    assert HFUploadManager(env.outputs, env.data).current.id == "upload-latest"


def test_a_rename_without_a_gguf_folder_or_records(env):
    response = rename(env, new=f"  {NEW}  ")
    assert response.status_code == 200
    assert response.json() == {
        "output_name": OLD, "new_name": NEW, "gguf_renamed": False, "gguf_files_renamed": 0, "records_updated": 0,
    }
    assert (env.outputs / NEW).is_dir() and not (env.outputs / ".gguf").exists()


def test_records_of_the_past_stay_as_they_are(env):
    deleted = add_job(env, "job-deleted", OLD, output_deleted=True)
    run = EvalRun(
        id="run1", status="completed", created_at=FINISHED, model_source=OLD,
        model_path=str(env.outputs / OLD), tasks=["arc_easy"],
    )
    env.evals.runs[run.id] = run
    env.evals._persist(run)
    item = OllamaImport(
        id="imp1", status="completed", output_name=OLD, model_name="m", base_url="http://x",
        quantize=None, created_at=FINISHED,
    )
    env.imports.current = item
    env.imports._persist(item)
    before = {
        path: path.read_bytes()
        for path in (
            env.data / "jobs" / "job-deleted" / "job.json",
            env.data / "evals" / "run1" / "run.json",
            env.data / "ollama_imports" / "imp1" / "import.json",
        )
    }

    assert rename(env).status_code == 200

    assert {path: path.read_bytes() for path in before} == before
    assert deleted.output_directory == f"/outputs/{OLD}"
    assert run.model_source == OLD and item.output_name == OLD


def test_a_file_can_take_the_name_another_one_gives_up(env):
    # Renaming "a" to "a-MTP": a-BF16 (plain) becomes a-MTP-BF16, the name of
    # the MTP conversion of "a", which becomes a-MTP-MTP-BF16.
    make_model(env.outputs / "a")
    write(env.outputs / ".gguf" / "a" / "a-BF16.gguf", "plain")
    write(env.outputs / ".gguf" / "a" / "a-MTP-BF16.gguf", "mtp")

    response = rename(env, "a", "a-MTP")

    assert response.status_code == 200 and response.json()["gguf_files_renamed"] == 2
    assert tree(env.outputs / ".gguf" / "a-MTP") == {"a-MTP-BF16.gguf": b"plain", "a-MTP-MTP-BF16.gguf": b"mtp"}


def test_only_names_the_import_produces_are_renamed():
    names = renamed_gguf_artifacts("m", "n")
    assert names["m-Q2_K.gguf"] == "n-Q2_K.gguf"
    assert names["m-MTP-Q6_K.gguf"] == "n-MTP-Q6_K.gguf"
    assert names["m-mmproj-F16.gguf"] == "n-mmproj-F16.gguf"
    # Muse Glimmer 1.5's projector is written in f32.
    assert names["m-mmproj-F32.gguf"] == "n-mmproj-F32.gguf"
    for name in ("m-Q5_K_M.gguf", "m-F16.gguf", "m-q4_k_m.gguf", "m-MTP-mmproj-F16.gguf", "mm-BF16.gguf"):
        assert name not in names


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize("name", ["", "   ", ".hidden", "a/b", "a b", "名稱", "x" * 121, "a\nb"])
def test_a_name_outside_the_rule_is_refused(env, name):
    response = rename(env, new=name)
    assert response.status_code == 400 and "新名稱只能" in response.json()["detail"]
    assert (env.outputs / OLD).is_dir()


def test_the_longest_name_and_names_without_a_dot_first_are_accepted(env):
    assert rename(env, new="_" + "x" * 119).status_code == 200
    assert rename(env, "_" + "x" * 119, "-a.b_c").status_code == 200


def test_the_same_name_is_refused(env):
    response = rename(env, new=OLD)
    assert response.status_code == 400 and response.json()["detail"] == "新名稱與目前的名稱相同"


@pytest.mark.parametrize("name", ["missing", "incomplete", ".gguf", "link"])
def test_only_a_complete_saved_model_can_be_renamed(env, name):
    incomplete = env.outputs / "incomplete"
    write(incomplete / "model.safetensors.index.json", json.dumps({"weight_map": {"x": "model-1.safetensors"}}))
    (env.outputs / ".gguf").mkdir()
    (env.outputs / "link").symlink_to(env.outputs / OLD)

    response = rename(env, name)

    assert response.status_code == 404 and "找不到" in response.json()["detail"]
    assert not (env.outputs / NEW).exists()


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        (lambda env: add_job(env, "j", OLD, status="running", finished=None), "Heretic 任務寫入"),
        (lambda env: add_job(env, "j", "x-abc123", status="queued", model=f"/outputs/{OLD}", finished=None),
         "Heretic 任務正以此模型為來源模型"),
        (lambda env: setattr(env.loras, "current", add_merge(env, "m", OLD, "base", status="running")),
         "LoRA 合併寫入"),
        (lambda env: setattr(env.loras, "current", add_merge(env, "m", "x", OLD, status="queued")),
         "LoRA 合併正以此模型為基底"),
        (lambda env: setattr(env.imports, "current", OllamaImport(
            id="i", status="running", output_name=OLD, model_name="m", base_url="http://x", quantize=None,
            created_at=FINISHED,
        )), "匯入 Ollama"),
        (lambda env: setattr(env.uploads, "current", add_upload(env, "u", OLD, "me/m", status="queued")),
         "上傳到 Hugging Face"),
        (lambda env: setattr(env.uploads, "current", add_upload(
            env, "u", OLD, "me/m", source="gguf", status="running", gguf_files=[f"{OLD}-BF16.gguf"],
        )), "上傳到 Hugging Face"),
        # An upload start() is still planning: not the current task yet.
        (lambda env: setattr(env.uploads, "_starting_output", (OLD, "output")), "上傳到 Hugging Face"),
        (lambda env: env.evals.runs.update(r=EvalRun(
            id="r", status="running", created_at=FINISHED, model_source=OLD,
            model_path=str((env.outputs / OLD).resolve()), tasks=["arc_easy"],
        )), "評測任務正在使用此模型"),
        # Tasks about to create a folder of the new name.
        (lambda env: add_job(env, "j", NEW, status="queued", finished=None), "執行中 Heretic 任務的輸出名稱"),
        (lambda env: setattr(env.loras, "current", add_merge(env, "m", NEW, "base", status="running")),
         "執行中 LoRA 合併的輸出名稱"),
        (lambda env: setattr(env.imports, "current", OllamaImport(
            id="i", status="queued", output_name=NEW, model_name="m", base_url="http://x", quantize=None,
            created_at=FINISHED, repo_id="org/repo",
        )), "Ollama 匯入任務的下載目標"),
    ],
)
def test_a_model_in_use_is_refused(env, setup, message):
    setup(env)
    response = rename(env)
    assert response.status_code == 409 and message in response.json()["detail"]
    assert (env.outputs / OLD).is_dir() and not (env.outputs / NEW).exists()


def test_tasks_on_other_models_do_not_block_a_rename(env):
    add_job(env, "j", "x-abc123", status="running", finished=None)
    env.loras.current = add_merge(env, "m", "x", "y", status="running")
    env.uploads.current = add_upload(env, "u", "x", "me/x", status="running")
    env.evals.runs["r"] = EvalRun(
        id="r", status="running", created_at=FINISHED, model_source=OLD, model_path=OLD,
        tasks=["arc_easy"], backend="ollama", base_url="http://x",
    )
    assert rename(env).status_code == 200


def test_the_base_of_a_running_mtp_import_is_refused(env):
    # "child" was merged on top of OLD, so an MTP import of it may read OLD's head.
    make_model(env.outputs / "child")
    add_merge(env, "m", "child", OLD)
    item = OllamaImport(
        id="i", status="running", output_name="child", model_name="m", base_url="http://x", quantize="q4_K_M",
        created_at=FINISHED, include_mtp=True,
    )
    env.imports.current = item
    response = rename(env)
    assert response.status_code == 409 and "MTP head" in response.json()["detail"]

    item.include_mtp = False
    assert rename(env).status_code == 200


@pytest.mark.parametrize("taken", ["file", "folder", "incomplete", "gguf"])
def test_a_taken_name_is_refused(env, taken):
    if taken == "file":
        write(env.outputs / NEW, "notes")
    elif taken == "folder":
        make_model(env.outputs / NEW)
    elif taken == "incomplete":
        (env.outputs / NEW).mkdir()
    else:
        write(env.outputs / ".gguf" / NEW / "Org-Q4_K_M.gguf")
    response = rename(env)
    assert response.status_code == 409 and NEW in response.json()["detail"]
    assert (env.outputs / OLD).is_dir()


def test_a_gguf_file_that_would_be_overwritten_is_refused(env):
    gguf = env.outputs / ".gguf" / OLD
    write(gguf / f"{OLD}-Q4_K_M.gguf", "ours")
    # Not the WebUI's name for anything of OLD, so it would stay and be overwritten.
    write(gguf / f"{NEW}-Q4_K_M.gguf", "someone else's")
    before = tree(gguf)

    response = rename(env)

    assert response.status_code == 409 and f"{NEW}-Q4_K_M.gguf" in response.json()["detail"]
    assert tree(gguf) == before and (env.outputs / OLD).is_dir() and not (env.outputs / NEW).exists()


@pytest.mark.parametrize("meanwhile", ["base renamed", "output name taken"])
def test_a_merge_checks_its_base_and_output_again_once_it_holds_the_lock(env, monkeypatch, meanwhile):
    write(env.data / "loras" / "adapter" / "adapter_config.json", "{}")
    write(env.data / "loras" / "adapter" / "adapter_model.safetensors", b"w")

    # Between start_merge's first checks and the task: what a rename can do there.
    def rename_meanwhile(base, output_dir):
        if meanwhile == "base renamed":
            (env.outputs / OLD).rename(env.outputs / NEW)
        else:
            make_model(env.outputs / "merged")

    monkeypatch.setattr(LoRAManager, "_check_merge_disk_space", staticmethod(rename_meanwhile))
    with pytest.raises(ValueError, match="基底模型" if meanwhile == "base renamed" else "同名 output"):
        env.loras.start_merge("adapter", OLD, "merged", env.outputs)
    assert env.loras.current is None


def test_an_upload_being_planned_already_reads_the_model(env, monkeypatch):
    from app.hf_upload import HFUploadError, HFUploadStartRequest

    seen = []

    def plan(request, token, token_accepted=None):
        seen.append((env.uploads.reading(OLD), env.uploads.reading(OLD, "gguf"), rename(env).status_code))
        raise HFUploadError(400, "no_token", "stop here")

    monkeypatch.setattr(env.uploads, "plan", plan)
    request = HFUploadStartRequest(source="output", output_name=OLD, repo_id="me/m", plan_digest="f" * 64)
    with pytest.raises(HFUploadError):
        env.uploads.start(request, "token")

    assert seen == [(True, False, 409)]
    assert not env.uploads.reading(OLD) and (env.outputs / OLD).is_dir()


# ---------------------------------------------------------------- the newest record wins


def test_moved_records_win_over_stale_ones_a_deleted_model_left_under_the_new_name(env):
    # A model once called NEW, deleted since, left these behind; they finished
    # later than the records of the model being renamed.
    add_job(env, "stale-job", NEW, model="stale/job-base", finished=LATER, output_deleted=True)
    add_merge(env, "stale-merge", NEW, "stale/merge-base", finished=LATER)
    add_upload(env, "stale-upload", NEW, "me/stale", finished=LATER)
    add_job(env, "real-job", OLD, model="real/base")
    add_upload(env, "real-upload", OLD, "me/real")
    assert recorded_merge_base(env.data, NEW) == ("stale/merge-base", "LoRA 合併紀錄")
    assert env.uploads.uploaded_repo(NEW) == "me/stale"

    assert rename(env).status_code == 200

    assert recorded_merge_base(env.data, NEW) == ("real/base", "Heretic 任務紀錄")
    assert output_provenance(env.data, NEW)["base"] == "real/base"
    assert env.uploads.uploaded_repo(NEW) == "me/real"
    # A model made under the name later still wins over the moved records.
    add_merge(env, "newer-merge", NEW, "newer/base", finished="2999-01-01T00:00:00+00:00")
    assert recorded_merge_base(env.data, NEW) == ("newer/base", "LoRA 合併紀錄")


def test_records_moved_together_keep_their_order(env):
    # Two records under OLD: the newer one won before the rename and still does.
    add_merge(env, "older", OLD, "older/base", finished=FINISHED)
    add_merge(env, "newer", OLD, "newer/base", finished=LATER)
    assert recorded_merge_base(env.data, OLD) == ("newer/base", "LoRA 合併紀錄")
    assert rename(env).status_code == 200
    assert recorded_merge_base(env.data, NEW) == ("newer/base", "LoRA 合併紀錄")


# ---------------------------------------------------------------- failure part-way


def snapshot(env) -> dict:
    return {
        "outputs": tree(env.outputs),
        "records": {
            path.relative_to(env.data).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in sorted(env.data.rglob("*"))
            if path.is_file()
        },
    }


def test_a_failure_part_way_is_undone(env, monkeypatch):
    for name in [*WEBUI_GGUFS, *OTHER_FILES]:
        write(env.outputs / ".gguf" / OLD / name, name)
    job = add_job(env, "job", OLD)
    add_job(env, "derived", "derived-abc123", status="failed", model=f"/outputs/{OLD}", config=True)
    add_merge(env, "merge", "child", OLD)
    upload = add_upload(env, "upload", OLD, "me/m", source="gguf", gguf_files=[f"{OLD}-BF16.gguf"])
    env.uploads.current = upload
    before = snapshot(env)

    real = main_module.write_record
    calls = []

    def failing(path, text):
        calls.append(path)
        # The last record write (the upload's) fails: four are rewritten by then.
        if len(calls) == 5:
            raise OSError("No space left on device")
        real(path, text)

    monkeypatch.setattr(main_module, "write_record", failing)
    response = rename(env)

    assert response.status_code == 500
    assert "No space left on device" in response.json()["detail"] and "已全部復原" in response.json()["detail"]
    assert snapshot(env) == before
    assert job.output_directory == f"/outputs/{OLD}" and job.output_renamed_at is None
    assert env.jobs.jobs["derived"].request["model"] == f"/outputs/{OLD}"
    assert upload.output_name == OLD and upload.gguf_files == [f"{OLD}-BF16.gguf"]

    # Nothing is left behind that blocks doing it again.
    monkeypatch.setattr(main_module, "write_record", real)
    assert rename(env).status_code == 200


def test_a_failed_file_rename_is_undone(env, monkeypatch):
    for name in WEBUI_GGUFS:
        write(env.outputs / ".gguf" / OLD / name, name)
    add_job(env, "job", OLD)
    before = snapshot(env)
    real = os.rename

    def failing(source, target):
        if Path(target).name == f"{NEW}-mmproj-F16.gguf":
            raise OSError("Input/output error")
        real(source, target)

    monkeypatch.setattr(os, "rename", failing)
    response = rename(env)

    assert response.status_code == 500 and "已全部復原" in response.json()["detail"]
    assert snapshot(env) == before
