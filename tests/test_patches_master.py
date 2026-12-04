"""Offline guards for the master channel's managed Heretic patches.

The vendored upstream-heretic/ snapshot is the same upstream commit the master
patches are written against, so applying them to a copy of it catches a patch
set and a snapshot that have drifted apart without network access or torch.
The patched sources are then inspected with ast (and small pieces of them run
against stand-ins) to pin the behaviour the WebUI relies on.
"""

import ast
import copy
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.heretic_version import HereticVersionManager

ROOT = Path(__file__).resolve().parent.parent
VENDORED = ROOT / "upstream-heretic"
PATCH_DIR = ROOT / "patches" / "heretic"

# Keys that describe what a single invocation does with an existing study.
AUTOMATION_KEYS = (
    "checkpoint_action",
    "trial_index",
    "model_action",
    "export_strategy",
    "max_shard_size",
)


def _git(directory: Path, *arguments: str) -> None:
    subprocess.run(
        [
            "git",
            "-c", "user.name=Test",
            "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false",
            "-C", str(directory),
            *arguments,
        ],
        capture_output=True, text=True, check=True,
    )


@pytest.fixture(scope="module")
def patched(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("master-patches")
    slot = root / "slot"
    shutil.copytree(
        VENDORED, slot, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    # Slots are Git checkouts, so apply the patches to one, like the updater does.
    _git(slot, "init", "-q")
    _git(slot, "add", "-A")
    _git(slot, "commit", "-q", "--no-verify", "-m", "vendored snapshot")
    manager = HereticVersionManager(root / "unused", root / "state.json", PATCH_DIR)
    results = manager._apply_patches(slot)
    source = slot / "src" / "heretic"
    return SimpleNamespace(
        results=results,
        config=ast.parse((source / "config.py").read_text(encoding="utf-8")),
        model=ast.parse((source / "model.py").read_text(encoding="utf-8")),
        main=ast.parse((source / "main.py").read_text(encoding="utf-8")),
    )


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    matches = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == name
    ]
    assert len(matches) == 1, f"class {name} not found"
    return matches[0]


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    matches = [
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(matches) == 1, f"{cls.name}.{name} not found"
    return matches[0]


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    matches = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    assert len(matches) == 1, f"function {name} not found"
    return matches[0]


def _is_attribute(node: ast.AST, owner: str, attribute: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attribute
        and isinstance(node.value, ast.Name)
        and node.value.id == owner
    )


def _template_calls(node: ast.AST) -> list[ast.Call]:
    return [
        call for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "apply_chat_template"
    ]


def _unpacks(call: ast.Call, owner: str, attribute: str) -> bool:
    return any(
        keyword.arg is None and _is_attribute(keyword.value, owner, attribute)
        for keyword in call.keywords
    )


def _run(statements: list[ast.stmt], namespace: dict[str, Any]) -> dict[str, Any]:
    # Runs a piece of the patched source against stand-ins, so behaviour can be
    # checked without importing Heretic (which needs torch).
    module = ast.Module(body=statements, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "<patched>", "exec"), namespace)
    return namespace


def test_master_patches_apply_cleanly_to_vendored_snapshot(patched):
    # Every patch must apply on top of the previous ones. "included_upstream"
    # would mean the snapshot is no longer pure upstream (or upstream merged
    # the change), and either way the snapshot and patches need a fresh look.
    names = sorted(path.name for path in PATCH_DIR.glob("*.patch"))
    assert names
    assert [result["name"] for result in patched.results] == names
    assert [result["status"] for result in patched.results] == ["applied"] * len(names)


def test_disable_thinking_setting_defaults_to_off(patched):
    settings = _class(patched.config, "Settings")
    fields = [
        node for node in settings.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "disable_thinking"
    ]
    assert len(fields) == 1
    field = fields[0]
    assert isinstance(field.annotation, ast.Name) and field.annotation.id == "bool"
    assert isinstance(field.value, ast.Call)
    defaults = [keyword.value for keyword in field.value.keywords if keyword.arg == "default"]
    assert len(defaults) == 1
    assert isinstance(defaults[0], ast.Constant) and defaults[0].value is False


def _settings_field(patched, name: str) -> ast.AnnAssign:
    fields = [
        node for node in _class(patched.config, "Settings").body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == name
    ]
    assert len(fields) == 1, f"setting {name} not found"
    return fields[0]


def _keyword(call: ast.Call, name: str) -> ast.expr:
    values = [keyword.value for keyword in call.keywords if keyword.arg == name]
    assert len(values) == 1, f"keyword {name} not found"
    return values[0]


def test_trust_remote_code_setting_is_opt_in_and_never_stored(patched):
    field = _settings_field(patched, "trust_remote_code")
    assert isinstance(field.annotation, ast.Name) and field.annotation.id == "bool"
    assert isinstance(field.value, ast.Call)
    default = _keyword(field.value, "default")
    assert isinstance(default, ast.Constant) and default.value is False
    # Excluded settings are left out of stored studies and reproduce.json and
    # are taken from the current invocation, so consent cannot be inherited.
    exclude = _keyword(field.value, "exclude")
    assert isinstance(exclude, ast.Constant) and exclude.value is True


def test_trust_setting_reaches_every_load_in_model_init(patched):
    init = _method(_class(patched.model, "Model"), "__init__")

    def assigns_trusted_models(statement: ast.stmt) -> bool:
        return isinstance(statement, ast.Assign) and any(
            _is_attribute(target, "self", "trusted_models")
            for target in statement.targets
        )

    def is_trust_guard(statement: ast.stmt) -> bool:
        return isinstance(statement, ast.If) and _is_attribute(
            statement.test, "settings", "trust_remote_code"
        )

    def loads(statement: ast.stmt, owner: str) -> list[ast.Call]:
        return [
            call for call in ast.walk(statement)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "from_pretrained"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == owner
        ]

    # The set is created exactly once (a later reset would drop the consent)
    # and seeded from the setting before the first load, which is the
    # tokenizer: that is where a repository's custom code first runs.
    created = [index for index, s in enumerate(init.body) if assigns_trusted_models(s)]
    guards = [index for index, s in enumerate(init.body) if is_trust_guard(s)]
    tokenizer = [index for index, s in enumerate(init.body) if loads(s, "AutoTokenizer")]
    assert len(created) == 1 and len(guards) == 1 and len(tokenizer) == 1
    assert created[0] < guards[0] < tokenizer[0]

    trusted: set[str] = set()
    for value in (False, True):
        owner = SimpleNamespace(trusted_models=trusted)
        _run(
            [init.body[guards[0]]],
            {
                "self": owner,
                "settings": SimpleNamespace(model="org/model", trust_remote_code=value),
            },
        )
        assert trusted == ({"org/model"} if value else set())

    # Tokenizer and processor take the same consent the model loads use;
    # without it they still pass None, which keeps the interactive prompt.
    calls = [
        call for statement in init.body
        for owner in ("AutoTokenizer", "AutoProcessor")
        for call in loads(statement, owner)
    ]
    assert len(calls) == 2
    for call in calls:
        expression = ast.Expression(body=copy.deepcopy(_keyword(call, "trust_remote_code")))
        code = compile(ast.fix_missing_locations(expression), "<patched>", "eval")
        for members, expected in (({"org/model"}, True), (set(), None)):
            namespace = {
                "self": SimpleNamespace(trusted_models=members),
                "settings": SimpleNamespace(model="org/model"),
            }
            assert eval(code, namespace) is expected


def test_generate_renders_with_thinking_kwargs(patched):
    model = _class(patched.model, "Model")

    prop = _method(model, "chat_template_kwargs")
    assert any(
        isinstance(decorator, ast.Name) and decorator.id == "property"
        for decorator in prop.decorator_list
    )
    function = copy.deepcopy(prop)
    function.decorator_list = []
    kwargs = _run([function], {"Any": Any})[prop.name]
    thinking_off = SimpleNamespace(settings=SimpleNamespace(disable_thinking=True))
    thinking_on = SimpleNamespace(settings=SimpleNamespace(disable_thinking=False))
    assert kwargs(thinking_off) == {"enable_thinking": False}
    assert kwargs(thinking_on) == {}

    calls = [
        call for call in _template_calls(_method(model, "generate"))
        if _is_attribute(call.func.value, "self", "tokenizer")
    ]
    assert len(calls) == 1
    call = calls[0]
    # The fixed-date override must survive next to the thinking flag.
    assert "strftime_now" in [keyword.arg for keyword in call.keywords]
    assert _unpacks(call, "self", "chat_template_kwargs")


def test_cot_probe_renders_like_generate(patched):
    run = _function(patched.main, "run")
    probes = [
        call for call in _template_calls(run)
        if call.args
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == "dummy_messages"
    ]
    assert len(probes) == 1
    # Without the flag, a template that closes the CoT block when thinking is
    # disabled is mistaken for one that only opens it, and the finalizer gets
    # appended after the already closed block.
    assert _unpacks(probes[0], "model", "chat_template_kwargs")

    # An explicit response_prefix still skips the probe entirely.
    guards = [
        node for node in ast.walk(run)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and _is_attribute(node.test.left, "settings", "response_prefix")
        and isinstance(node.test.ops[0], ast.Is)
        and isinstance(node.test.comparators[0], ast.Constant)
        and node.test.comparators[0].value is None
        and any(child is probes[0] for child in ast.walk(node))
    ]
    assert guards


def test_continue_keeps_invocation_automation_keys(patched):
    run = _function(patched.main, "run")
    branches = [
        node for node in ast.walk(run)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "action"
        and isinstance(node.test.comparators[0], ast.Constant)
        and node.test.comparators[0].value == "continue"
    ]
    assert len(branches) == 1
    body = branches[0].body

    restore = next(
        index for index, statement in enumerate(body)
        if any(
            isinstance(node, ast.Attribute) and node.attr == "model_validate_init_only"
            for node in ast.walk(statement)
        )
    )
    loops = [
        statement for statement in body[restore + 1:]
        if isinstance(statement, ast.For)
        and isinstance(statement.iter, ast.Tuple)
        and any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setattr"
            for node in ast.walk(statement)
        )
    ]
    assert len(loops) == 1
    fields = {
        element.value for element in loops[0].iter.elts
        if isinstance(element, ast.Constant)
    }
    assert set(AUTOMATION_KEYS) <= fields

    # Run the branch itself: the stored settings come back for everything
    # else, but this invocation's automation keys win.
    stored = {
        "model": "stored/model",
        "n_trials": 40,
        "disable_thinking": True,
        "response_prefix": "",
        "checkpoint_action": None,
        "trial_index": 0,
        "model_action": "save",
        "export_strategy": "merge",
        "max_shard_size": "5GB",
    }
    invocation = SimpleNamespace(
        model="invocation/model",
        n_trials=2,
        disable_thinking=False,
        response_prefix=None,
        checkpoint_action="continue",
        trial_index=3,
        model_action="save",
        export_strategy="adapter",
        max_shard_size="2GB",
        save_directory="/outputs/reexport",
    )

    class Settings:
        @staticmethod
        def model_validate_init_only(values, current):
            # Mirrors upstream: excluded settings come from the invocation.
            return SimpleNamespace(**values, save_directory=current.save_directory)

    namespace = _run(
        body,
        {
            "json": json,
            "Settings": Settings,
            "settings": invocation,
            "existing_study": SimpleNamespace(
                user_attrs={"settings": json.dumps(stored)}
            ),
        },
    )
    settings = namespace["settings"]
    for key in AUTOMATION_KEYS:
        assert getattr(settings, key) == getattr(invocation, key), key
    for key in ("model", "n_trials", "disable_thinking", "response_prefix"):
        assert getattr(settings, key) == stored[key], key
    assert settings.save_directory == "/outputs/reexport"
