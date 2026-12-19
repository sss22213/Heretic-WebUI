"""Offline guards for the master channel's managed Heretic patches.

The vendored upstream-heretic/ snapshot is the same upstream commit the master
patches are written against, so applying them to a copy of it catches a patch
set and a snapshot that have drifted apart without network access or torch.
The patched sources are then inspected with ast (and small pieces of them run
against stand-ins) to pin the behaviour the WebUI relies on.
"""

import ast
import collections.abc
import contextlib
import copy
import dataclasses
import enum
import functools
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

from app import lora_merge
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
        evaluator=ast.parse((source / "evaluator.py").read_text(encoding="utf-8")),
        utils=ast.parse((source / "utils.py").read_text(encoding="utf-8")),
        low_vram=ast.parse((source / "low_vram.py").read_text(encoding="utf-8")),
        abliteration=ast.parse(
            (source / "modifiers" / "abliteration.py").read_text(encoding="utf-8")
        ),
        ara=ast.parse((source / "modifiers" / "ara.py").read_text(encoding="utf-8")),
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


def test_low_vram_moe_setting_is_off_by_default_and_stored_with_the_study(patched):
    field = _settings_field(patched, "low_vram_moe")
    assert isinstance(field.annotation, ast.Name) and field.annotation.id == "bool"
    assert isinstance(field.value, ast.Call)
    default = _keyword(field.value, "default")
    assert isinstance(default, ast.Constant) and default.value is False
    # Packed experts change every score, so a continued study must load the
    # model the way its first run did: the setting may not be an excluded one.
    assert "exclude" not in [keyword.arg for keyword in field.value.keywords]


def test_every_model_load_goes_through_the_low_vram_loader(patched):
    model = _class(patched.model, "Model")

    def is_model_class(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "get_model_class"
        )

    loads = [
        call for call in ast.walk(model)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "load_pretrained"
    ]
    # The first load in __init__ and the reload between trials.
    assert len(loads) == 2
    for call in loads:
        model_class, name, low_vram = call.args
        assert is_model_class(model_class)
        assert isinstance(name, ast.Attribute) and name.attr == "model"
        assert isinstance(low_vram, ast.Attribute) and low_vram.attr == "low_vram_moe"
        # What the stock load passed still reaches from_pretrained.
        assert {"dtype", "device_map", "max_memory", "trust_remote_code"} <= {
            keyword.arg for keyword in call.keywords
        }

    # Only the CPU reload for merging a bitsandbytes model still loads directly,
    # and merging is refused in this mode before it gets there.
    direct = [
        call for method in model.body if isinstance(method, ast.FunctionDef)
        for call in ast.walk(method)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "from_pretrained"
        and is_model_class(call.func.value)
    ]
    assert len(direct) == 1
    merge = _method(model, "get_merged_model")
    assert any(call is direct[0] for call in ast.walk(merge))
    guards = [
        index for index, statement in enumerate(merge.body)
        if isinstance(statement, ast.If)
        and isinstance(statement.test, ast.Attribute)
        and statement.test.attr == "low_vram_moe"
        and any(isinstance(node, ast.Raise) for node in statement.body)
    ]
    assert len(guards) == 1
    reload_statement = next(
        index for index, statement in enumerate(merge.body)
        if any(call is direct[0] for call in ast.walk(statement))
    )
    assert guards[0] < reload_statement


def test_low_vram_loader_is_a_plain_load_when_the_mode_is_off(patched):
    function = _function(patched.low_vram, "load_pretrained")
    load = _run([function], {"Any": Any, "PreTrainedModel": object})[function.name]
    calls = []

    class ModelClass:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append((name, kwargs))
            return "loaded"

    kwargs = {"dtype": "auto", "device_map": "auto", "max_memory": None, "revision": "abc"}
    assert load(ModelClass, "org/model", False, **kwargs) == "loaded"
    assert calls == [("org/model", kwargs)]


def test_low_vram_packing_only_intercepts_loaded_weights(patched):
    function = _function(patched.low_vram, "_packing_on_load")
    packed = []

    class Tensor:
        def __init__(self, is_meta: bool):
            self.is_meta = is_meta

    class Experts:
        def __init__(self):
            self._parameters = {}

    namespace = _run(
        [function],
        {
            "contextmanager": contextlib.contextmanager,
            "Iterator": collections.abc.Iterator, "Callable": collections.abc.Callable,
            "Any": Any, "Module": object,
            "Tensor": Tensor,
            "_pack": lambda module, name, value: packed.append((name, value)),
        },
    )
    packing = namespace[function.name]

    module = Experts()
    with packing({Experts: ("down_proj",)}):
        assert "__setattr__" in Experts.__dict__
        # Construction: no placeholder exists yet, so nothing is packed even
        # if the framework builds the parameter on a real device first.
        built = Tensor(is_meta=False)
        module.down_proj = built
        assert module.down_proj is built and not packed
        # Loading: the real weights replace the meta-device placeholder.
        module._parameters["down_proj"] = Tensor(is_meta=True)
        loaded = Tensor(is_meta=False)
        module.down_proj = loaded
        assert packed == [("down_proj", loaded)]
        # Other attributes and other tensors are none of its business.
        module.num_experts = 16
        module.gate = Tensor(is_meta=False)
        module._parameters["down_proj"] = Tensor(is_meta=True)
        module.down_proj = Tensor(is_meta=True)
        assert len(packed) == 1 and module.num_experts == 16
    # The class behaves as before once loading is over.
    assert "__setattr__" not in Experts.__dict__

    class Custom(Experts):
        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)

    own = Custom.__dict__["__setattr__"]
    with pytest.raises(RuntimeError):
        with packing({Custom: ("down_proj",)}):
            assert Custom.__dict__["__setattr__"] is not own
            raise RuntimeError("load failed")
    assert Custom.__dict__["__setattr__"] is own


def test_low_vram_table_is_assembled_from_its_pieces_in_numerical_order(patched):
    function = _function(patched.low_vram, "_load_into_ram")
    writes = []

    class Table:
        def __setitem__(self, rows: slice, value: str):
            writes.append((rows.start, rows.stop, value))

    class Owner:
        def __init__(self):
            self._parameters = {"weight": None}

    class FakeModel:
        dtype = "bf16"

        def __init__(self):
            self.owner = Owner()

        def get_submodule(self, name: str):
            assert name == "model.layers.1.ple.table"
            return self.owner

    class Checkpoint:
        def __init__(self, files: dict[str, tuple[int, ...]]):
            self.files = files

        def shape(self, key: str) -> tuple[int, ...]:
            return self.files[key]

        def tensor(self, key: str) -> str:
            return key

    allocated = []

    def empty(shape, dtype):
        allocated.append((shape, dtype))
        return Table()

    load = _run(
        [function],
        {
            "re": __import__("re"), "torch": SimpleNamespace(empty=empty),
            "Parameter": lambda weights, requires_grad: (weights, requires_grad),
            "PreTrainedModel": object, "_Checkpoint": object,
        },
    )[function.name]
    name = "model.layers.1.ple.table.weight"
    prefix = "model.layers.1.ple.table.shard_"

    # Twelve stored pieces, listed the way a sorted index lists them: 0, 1, 10, 11, 2...
    pieces = {f"{prefix}{number}.weight": (5, 4) for number in sorted(range(12), key=str)}
    pieces["model.layers.1.ple.table.shard_3.bias"] = (5,)
    pieces["model.layers.10.ple.table.shard_0.weight"] = (5, 4)
    model = FakeModel()
    load(model, name, (60, 4), Checkpoint(pieces))
    assert allocated == [((60, 4), "bf16")]
    assert writes == [(5 * n, 5 * n + 5, f"{prefix}{n}.weight") for n in range(12)]
    weights, requires_grad = model.owner._parameters["weight"]
    assert isinstance(weights, Table) and requires_grad is False

    # Stored whole under its own name.
    writes.clear()
    load(FakeModel(), name, (60, 4), Checkpoint({name: (60, 4)}))
    assert writes == [(0, 60, name)]

    # A gap in the numbering or a size that does not add up would silently
    # misalign every row after it.
    gap = {key: shape for key, shape in pieces.items() if not key.endswith("shard_7.weight")}
    for files, shape, match in (
        (gap, (55, 4), "not found"),
        ({}, (60, 4), "not found"),
        (pieces, (64, 4), "shape"),
        (pieces, (60, 8), "shape"),
    ):
        with pytest.raises(Exception, match=match):
            load(FakeModel(), name, shape, Checkpoint(files))


def test_low_vram_unplaced_parameters_are_neither_loaded_nor_initialized(patched):
    function = _function(patched.low_vram, "_constructed_without")

    class Owner:
        def __init__(self):
            self._parameters = {"weight": "placeholder"}

    class Base:
        _keys_to_ignore_on_load_unexpected = [r"^mtp\."]

        def __init__(self, config):
            self.config = config
            self.owner = Owner()

        def get_submodule(self, name: str):
            assert name == "model.table"
            return self.owner

    class FakeModel(Base):
        pass

    constructed_without = _run(
        [function],
        {
            "contextmanager": contextlib.contextmanager, "Iterator": collections.abc.Iterator,
            "Any": Any, "Module": object, "re": __import__("re"),
        },
    )[function.name]

    with constructed_without(FakeModel, ("model.table.weight",)):
        model = FakeModel("config")
        # Construction itself still ran, then the parameter was taken out.
        assert model.config == "config"
        assert model.owner._parameters == {"weight": None}
        assert model.owner._is_hf_initialized is True
        # Its checkpoint entries are skipped on purpose, so not reported.
        assert FakeModel._keys_to_ignore_on_load_unexpected == [r"^mtp\.", r"model\.table\.weight$"]
    # Nothing of this stays on the class.
    assert "__init__" not in FakeModel.__dict__
    assert "_keys_to_ignore_on_load_unexpected" not in FakeModel.__dict__
    assert FakeModel("config").owner._parameters == {"weight": "placeholder"}


def test_low_vram_packed_weights_are_kept_out_of_parameters_and_buffers(patched):
    pack = _function(patched.low_vram, "_pack")
    source = ast.unparse(pack)
    # Parameters would be counted, moved, saved and wrapped by PEFT; buffers
    # are overwritten with uninitialized memory by Transformers after loading.
    assert "_parameters.pop(name" in source
    assert "register_buffer" not in source and "register_parameter" not in source
    assert "_is_hf_initialized = True" in source


class _FakeTensor:
    def __init__(self, shape, dtype="bf16"):
        self.shape = tuple(shape)
        self.dtype = dtype

    def detach(self):
        return self

    def reshape(self, *shape):
        total = math.prod(self.shape)
        known = math.prod(size for size in shape if size != -1)
        return _FakeTensor([total // known if size == -1 else size for size in shape], self.dtype)

    def to(self, dtype):
        return _FakeTensor(self.shape, dtype)


def _forward_stub(*args, **kwargs):
    raise AssertionError("packing must not run a forward pass")


def _packing_namespace(patched, monkeypatch, quantized):
    def quantize_4bit(value, blocksize, quant_type):
        quantized.append((value.shape, blocksize, quant_type))
        total = math.prod(value.shape)
        return (
            _FakeTensor((total // 2, 1), "uint8"),
            SimpleNamespace(absmax=_FakeTensor((total // blocksize,), "float32")),
        )

    monkeypatch.setitem(sys.modules, "bitsandbytes", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "bitsandbytes.functional", SimpleNamespace(quantize_4bit=quantize_4bit)
    )
    constants = [
        node for node in patched.low_vram.body
        if isinstance(node, ast.Assign)
        and node.targets[0].id in ("PACKED_ATTRIBUTE", "BLOCK_SIZE", "QUANT_TYPE")
    ]
    assert len(constants) == 3
    return _run(
        [*constants, _function(patched.low_vram, "_pack")],
        {"Module": object, "Tensor": _FakeTensor, "partial": functools.partial, "_forward": _forward_stub},
    )


class _FakeExperts:
    def __init__(self, names):
        self._parameters = dict.fromkeys(names, "placeholder")

    def forward(self):
        return "own forward"


def test_low_vram_packs_each_expert_into_rows_of_its_own(patched, monkeypatch):
    quantized = []
    namespace = _packing_namespace(patched, monkeypatch, quantized)
    pack, attribute = namespace["_pack"], namespace["PACKED_ATTRIBUTE"]

    module = _FakeExperts(["gate_up_proj", "down_proj"])
    own_forward = module.forward
    pack(module, "gate_up_proj", _FakeTensor((16, 64, 32)))
    pack(module, "down_proj", _FakeTensor((16, 32, 32)))

    # One call per parameter, with one row per expert and without the second
    # quantization of the scales, which could not be undone for single experts.
    assert quantized == [((16, 64 * 32), 64, "nf4"), ((16, 32 * 32), 64, "nf4")]
    blocks, scales, shape, dtype = module.__dict__[attribute]["gate_up_proj"]
    assert blocks.shape == (16, 64 * 32 // 2)
    # A scale per block of 64 weights, held in the data type of the weights.
    assert (scales.shape, scales.dtype) == ((16, 32), "bf16")
    assert (shape, dtype) == ((16, 64, 32), "bf16")
    assert module.__dict__[attribute]["down_proj"][0].shape == (16, 32 * 32 // 2)
    # Gone as parameters, and the forward pass is replaced exactly once,
    # wrapping the module's own.
    assert module._parameters == {} and module._is_hf_initialized is True
    assert module.forward.func is _forward_stub
    assert module.forward.args == (module, own_forward)


def test_low_vram_refuses_experts_whose_blocks_would_span_two_experts(patched, monkeypatch):
    quantized = []
    pack = _packing_namespace(patched, monkeypatch, quantized)["_pack"]
    module = _FakeExperts(["down_proj"])
    with pytest.raises(Exception, match="do not divide into blocks of 64"):
        pack(module, "down_proj", _FakeTensor((16, 10, 10)))
    # Nothing was touched.
    assert not quantized and module._parameters == {"down_proj": "placeholder"}


def test_low_vram_forward_only_takes_the_routed_path_for_the_layout_it_computes(patched):
    events = []

    class Experts:
        has_gate = True
        has_bias = False
        is_transposed = False
        has_post_expert_norm = False
        _is_expert_parallel = False

        def __init__(self, names):
            self._packed_parameters = dict.fromkeys(names, "packed")

    def own_forward(*args, **kwargs):
        events.append(("own forward", args, kwargs, sorted(
            name for name in module.__dict__ if name.endswith("_proj")
        )))
        if kwargs.get("fail"):
            raise RuntimeError("forward failed")
        return "own result"

    namespace = _run(
        [
            _function(patched.low_vram, "_has_plain_gated_layout"),
            _function(patched.low_vram, "_forward"),
        ],
        {
            "Module": object, "Callable": collections.abc.Callable, "Any": Any,
            "PACKED_ATTRIBUTE": "_packed_parameters",
            "ABLATION_ATTRIBUTE": "_ablation",
            "_unpack": lambda module, name: f"all of {name}",
            "_routed_forward": lambda module, *args, **kwargs: ("routed", args, kwargs),
        },
    )
    forward = namespace["_forward"]

    module = Experts(["gate_up_proj", "down_proj"])
    assert forward(module, own_forward, "hidden", "index", "weights") == (
        "routed", ("hidden", "index", "weights"), {},
    )
    assert not events

    # Biases, transposed weights, a missing gate, a norm after each expert or
    # expert parallelism are not what the routed pass computes: the module's
    # own forward pass runs instead, with all weights unpacked for its duration.
    for attribute, value in (
        ("has_bias", True), ("is_transposed", True), ("has_gate", False),
        ("has_post_expert_norm", True), ("_is_expert_parallel", True),
    ):
        module = Experts(["gate_up_proj", "down_proj"])
        setattr(module, attribute, value)
        events.clear()
        assert forward(module, own_forward, "hidden") == "own result"
        assert events == [("own forward", ("hidden",), {}, ["down_proj", "gate_up_proj"])]
        assert "gate_up_proj" not in module.__dict__ and "down_proj" not in module.__dict__

    # So are other parameter names, and classes Transformers did not describe.
    module = Experts(["up_proj", "down_proj"])
    assert forward(module, own_forward, "hidden") == "own result"

    class Undescribed:
        def __init__(self):
            self._packed_parameters = dict.fromkeys(["gate_up_proj", "down_proj"], "packed")

    module = Undescribed()
    assert forward(module, own_forward, "hidden") == "own result"

    # The unpacked weights do not outlive a failed forward pass either.
    with pytest.raises(RuntimeError):
        forward(module, own_forward, "hidden", fail=True)
    assert "gate_up_proj" not in module.__dict__ and "down_proj" not in module.__dict__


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
    thinking_off = SimpleNamespace(
        settings=SimpleNamespace(disable_thinking=True), thinking_forced=False,
    )
    thinking_on = SimpleNamespace(
        settings=SimpleNamespace(disable_thinking=False), thinking_forced=False,
    )
    assert kwargs(thinking_off) == {"enable_thinking": False}
    assert kwargs(thinking_on) == {}

    calls = [
        call for call in _template_calls(_method(model, "generate"))
        if _is_attribute(call.func.value, "self", "tokenizer")
    ]
    assert len(calls) == 1
    call = calls[0]
    # The fixed-date override must survive next to the thinking flag (as an
    # argument where 0014 could not give the template the date itself).
    assert "strftime_fixed_date" in ast.unparse(call)
    assert _unpacks(call, "self", "chat_template_kwargs")


def test_thinking_can_be_forced_on_for_measuring_its_directions(patched):
    model = _class(patched.model, "Model")

    prop = copy.deepcopy(_method(model, "chat_template_kwargs"))
    prop.decorator_list = []
    manager = _method(model, "thinking_enabled")
    namespace = _run(
        [prop, copy.deepcopy(manager)],
        {
            "Any": Any, "Iterator": collections.abc.Iterator,
            "contextmanager": contextlib.contextmanager,
        },
    )
    kwargs, thinking_enabled = namespace["chat_template_kwargs"], namespace["thinking_enabled"]

    for disable_thinking in (True, False):
        instance = SimpleNamespace(
            settings=SimpleNamespace(disable_thinking=disable_thinking), thinking_forced=False,
        )
        configured = kwargs(instance)
        with thinking_enabled(instance):
            # Named explicitly: a template may leave thinking off when it is not told.
            assert kwargs(instance) == {"enable_thinking": True}
        assert kwargs(instance) == configured
        # The configured rendering comes back even when measuring fails.
        with pytest.raises(RuntimeError):
            with thinking_enabled(instance):
                raise RuntimeError("out of memory")
        assert instance.thinking_forced is False and kwargs(instance) == configured

    # Off until a modifier asks for it.
    init = _method(model, "__init__")
    assert [
        ast.unparse(statement) for statement in init.body
        if isinstance(statement, ast.Assign)
        and _is_attribute(statement.targets[0], "self", "thinking_forced")
    ] == ["self.thinking_forced = False"]

    # The response prefix was found for the configured rendering (it may be what
    # closes the reasoning block), so it stays off the forced one.
    prefix_guards = [
        ast.unparse(node.test) for node in ast.walk(_method(model, "generate"))
        if isinstance(node, ast.If) and "response_prefix" in ast.unparse(node.test)
    ]
    assert prefix_guards == ["self.settings.response_prefix and (not self.thinking_forced)"]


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


class _Array:
    """Just enough of a tensor for the arithmetic of an ablation: a matrix as a list of rows."""

    def __init__(self, values, dtype="bf16", device="cpu"):
        self.values = values
        self.dtype = dtype
        self.device = device

    def _like(self, values):
        return _Array(values, self.dtype, self.device)

    def float(self):
        return _Array(self.values, "float32", self.device)

    def to(self, dtype=None, device=None):
        return _Array(self.values, dtype or self.dtype, device or self.device)

    def cpu(self):
        return _Array(self.values, self.dtype, "cpu")

    def contiguous(self):
        return _Array(self.values, self.dtype, self.device)

    @property
    def T(self):
        return self._like([list(column) for column in zip(*self.values)])

    def __matmul__(self, other):
        return self._like(
            [
                [sum(a * b for a, b in zip(row, column)) for column in zip(*other.values)]
                for row in self.values
            ]
        )

    def __mul__(self, scalar):
        return self._like([[value * scalar for value in row] for row in self.values])

    __rmul__ = __mul__

    def __sub__(self, other):
        return self._like(
            [[a - b for a, b in zip(row, other_row)] for row, other_row in zip(self.values, other.values)]
        )


class _View(_Array):
    """An _Array that stays a view of another tensor until it is made contiguous."""

    def to(self, dtype=None, device=None):
        return _View(self.values, dtype or self.dtype, device or self.device)

    def cpu(self):
        return _View(self.values, self.dtype, "cpu")


class _PlainExperts:
    has_gate = True
    has_bias = False
    is_transposed = False
    has_post_expert_norm = False
    _is_expert_parallel = False

    def __init__(self, names=("gate_up_proj", "down_proj")):
        self._packed_parameters = {
            name: (_Array([[0]], "uint8", "cuda:0"), "scales", (4, 2, 2), "bf16") for name in names
        }


def _ablation_namespace(patched, **overrides):
    functions = [
        _function(patched.low_vram, name)
        for name in (
            "_has_plain_gated_layout", "_forward", "packed_experts", "ablate_experts",
            "restore_experts", "save_expert_ablations",
        )
    ]
    return _run(
        functions,
        {
            "Module": object, "Tensor": _Array, "Callable": collections.abc.Callable, "Any": Any,
            "PACKED_ATTRIBUTE": "_packed_parameters", "ABLATION_ATTRIBUTE": "_ablation",
            "EXPERT_ABLATION_FILE": "expert_ablation.safetensors",
            "torch": SimpleNamespace(float32="float32", tensor=lambda value, dtype: (value, dtype)),
            "os": os, "print": lambda *args, **kwargs: None,
            **overrides,
        },
    )


def test_low_vram_ablation_removes_the_direction_from_the_experts_output(patched):
    output = _Array([[2.0, 4.0, 6.0], [1.0, -1.0, 0.5]])
    namespace = _ablation_namespace(
        patched, _routed_forward=lambda module, *args, **kwargs: output,
    )
    forward, ablate, restore = (
        namespace[name] for name in ("_forward", "ablate_experts", "restore_experts")
    )

    module = _PlainExperts()
    # Nothing ablated: the routed output as it is.
    assert forward(module, None, "hidden") is output

    ablate(module, _Array([[0.0, 1.0, 0.0]], "float64"), 0.75)
    directions, weight, readers = module.__dict__["_ablation"]
    # Kept in float32 on the device of the packed weights.
    assert (directions.dtype, directions.device, weight) == ("float32", "cuda:0", 0.75)
    # Read along the directions themselves unless told otherwise.
    assert readers is directions
    result = forward(module, None, "hidden")
    # Only the component along the direction shrinks, to 1 - weight of itself,
    # and the output keeps its data type.
    assert result.values == [pytest.approx([2.0, 1.0, 6.0]), pytest.approx([1.0, -0.25, 0.5])]
    assert result.dtype == "bf16"

    # Several directions, as orthonormal rows: what lies in their span shrinks,
    # whichever vectors span it, and the rest of the output stays.
    ablate(module, _Array([[0.0, 0.6, 0.8], [0.0, 0.8, -0.6]]), 0.75)
    result = forward(module, None, "hidden")
    assert result.values == [pytest.approx([2.0, 1.0, 1.5]), pytest.approx([1.0, -0.25, 0.125])]

    # With readers, how much of a direction the output has is read along its
    # reader, and that much of the direction is removed: here the second
    # component loses half the first one as well as itself.
    ablate(module, _Array([[0.0, 1.0, 0.0]]), 1.0, _Array([[0.5, 1.0, 0.0]], "float64"))
    directions, weight, readers = module.__dict__["_ablation"]
    assert readers is not directions
    assert (readers.dtype, readers.device) == ("float32", "cuda:0")
    result = forward(module, None, "hidden")
    assert result.values == [pytest.approx([2.0, -1.0, 6.0]), pytest.approx([1.0, -0.5, 0.5])]

    restore(module)
    assert "_ablation" not in module.__dict__ and forward(module, None, "hidden") is output
    # Restoring what was never ablated is fine.
    restore(module)


def test_low_vram_only_offers_experts_whose_output_is_a_sum_of_projections(patched):
    packed_experts = _ablation_namespace(patched)["packed_experts"]

    plain = _PlainExperts()
    with_bias = _PlainExperts()
    with_bias.has_bias = True
    ungated = _PlainExperts(("up_proj", "down_proj"))
    not_packed = SimpleNamespace(has_gate=True)
    layer = SimpleNamespace(modules=lambda: [not_packed, with_bias, plain, ungated])
    # A bias or a norm after each expert would not go through the output
    # projection, so removing a direction from the sum would be a different edit.
    assert packed_experts(layer) == [plain]


def test_low_vram_saves_expert_ablations_under_checkpoint_names(patched, tmp_path):
    saved = []
    namespace = _ablation_namespace(
        patched, save_file=lambda tensors, path: saved.append((tensors, path)),
    )
    ablate, save = namespace["ablate_experts"], namespace["save_expert_ablations"]

    untouched, ablated = _PlainExperts(), _PlainExperts()
    base_model = SimpleNamespace(
        named_modules=lambda: [
            ("", SimpleNamespace()),
            ("model.layers.0.mlp.experts", untouched),
            ("model.layers.1.mlp.experts", ablated),
        ]
    )
    # PEFT wraps the model and prefixes every name; the file uses the model's own.
    peft_model = SimpleNamespace(get_base_model=lambda: base_model)

    # Without an ablation there is no file: the adapter is complete by itself.
    save(peft_model, str(tmp_path))
    assert not saved

    ablate(ablated, _Array([[0.0, 1.0], [1.0, 0.0]], "float64", "cuda:0"), 1.25)
    save(peft_model, str(tmp_path))
    ((tensors, path),) = saved
    assert path == str(tmp_path / "expert_ablation.safetensors")
    assert set(tensors) == {
        "model.layers.1.mlp.experts.down_proj.direction",
        "model.layers.1.mlp.experts.down_proj.weight",
    }
    direction = tensors["model.layers.1.mlp.experts.down_proj.direction"]
    # One row per ablated direction.
    assert direction.values == [[0.0, 1.0], [1.0, 0.0]]
    assert (direction.device, direction.dtype) == ("cpu", "float32")
    assert tensors["model.layers.1.mlp.experts.down_proj.weight"] == (1.25, "float32")

    # The WebUI's merge is what reads this file: same file name, and entries it
    # resolves to the experts' tensor in the checkpoint.
    (file_name,) = [
        node.value.value for node in patched.low_vram.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "EXPERT_ABLATION_FILE"
    ]
    assert file_name == lora_merge.EXPERT_ABLATION_FILE == "expert_ablation.safetensors"
    assert {lora_merge.ABLATION_KEY.match(key)["tensor"] for key in tensors} == {
        "model.layers.1.mlp.experts.down_proj"
    }

    # A model that is not wrapped is named as it is.
    saved.clear()
    save(base_model, str(tmp_path))
    assert set(saved[0][0]) == set(tensors)

    # Plain ablation passes the directions as their own readers. Moving them to
    # the experts' device makes a copy of each, and that must not turn them into
    # readers of their own: the file would name a part the edit does not have.
    saved.clear()
    basis = _Array([[0.0, 1.0], [1.0, 0.0]], "float64", "cuda:0")
    ablate(ablated, basis, 1.25, basis)
    save(base_model, str(tmp_path))
    assert set(saved[0][0]) == set(tensors)

    # Readers that are not the directions are part of the edit, so they are saved
    # too, under a name the merge knows to belong to the same tensor.
    saved.clear()
    ablate(
        ablated,
        _View([[0.0, 1.0], [1.0, 0.0]], "float64", "cuda:0"),
        1.25,
        _View([[0.5, 1.0], [1.0, 0.5]], "float64", "cuda:0"),
    )
    save(base_model, str(tmp_path))
    with_readers = saved[0][0]
    assert set(with_readers) == set(tensors) | {"model.layers.1.mlp.experts.down_proj.reader"}
    reader = with_readers["model.layers.1.mlp.experts.down_proj.reader"]
    assert reader.values == [[0.5, 1.0], [1.0, 0.5]]
    assert (reader.device, reader.dtype) == ("cpu", "float32")
    # On a GPU the solver returns the readers as a view of another tensor, and
    # safetensors refuses to save one: Heretic then reports the error, leaves the
    # file out and still ends as if the export had worked.
    assert not any(isinstance(tensor, _View) for tensor in with_readers.values())
    assert {lora_merge.ABLATION_KEY.match(key)["tensor"] for key in with_readers} == {
        "model.layers.1.mlp.experts.down_proj"
    }


def _abliteration_method(patched, name):
    return _method(_class(patched.abliteration, "Abliteration"), name)


def _fake_abliteration_model(layer_count, packed_layers):
    layers = [SimpleNamespace(index=index) for index in range(layer_count)]
    model = SimpleNamespace(
        get_layers=lambda: layers,
        get_modifiable_components=lambda: ["attn.o_proj", "mlp.down_proj"],
        reset_model=lambda: True,
    )
    experts = {index: f"experts {index}" for index in packed_layers}
    packed = lambda layer: [experts[layer.index]] if layer.index in experts else []
    return model, SimpleNamespace(get_model=lambda: model), packed


def test_abliteration_ablates_packed_experts_with_their_own_weight_kernel(patched):
    ablated = []
    model, ctx, packed = _fake_abliteration_model(6, packed_layers=range(6))
    namespace = _run(
        [_abliteration_method(patched, "_ablate_packed_experts")],
        {
            "Context": object, "Parameters": object, "Tensor": object,
            "EXPERTS_COMPONENT": "mlp.experts.down_proj",
            "packed_experts": packed,
            "ablate_experts": lambda experts, direction, weight, readers: ablated.append(
                (experts, direction, round(weight, 6), readers)
            ),
        },
    )
    ablate = namespace["_ablate_packed_experts"]
    modifier = SimpleNamespace()
    kernel = SimpleNamespace(
        max_weight=1.2, max_weight_position=3.0, min_weight=0.4, min_weight_distance=2.0,
    )
    parameters = SimpleNamespace(weight_distributions={"mlp.experts.down_proj": kernel})

    for layer_index in range(6):
        ablate(
            modifier, ctx, parameters, layer_index,
            f"basis {layer_index}", f"readers {layer_index}",
        )
    # Full weight at the peak, falling linearly to the minimum weight at the
    # distance limit, nothing beyond it; each layer with the directions and the
    # readers it is given.
    assert ablated == [
        ("experts 1", "basis 1", 0.4, "readers 1"),
        ("experts 2", "basis 2", 0.8, "readers 2"),
        ("experts 3", "basis 3", 1.2, "readers 3"),
        ("experts 4", "basis 4", 0.8, "readers 4"),
        ("experts 5", "basis 5", 0.4, "readers 5"),
    ]

    # A weight of zero leaves the experts alone, and so does a trial recorded
    # before packed experts were a component.
    ablated.clear()
    kernel.max_weight = kernel.min_weight = 0.0
    ablate(modifier, ctx, parameters, 3, "basis", "readers")
    ablate(modifier, ctx, SimpleNamespace(weight_distributions={}), 3, "basis", "readers")
    assert not ablated


class _Vector:
    """A direction as a list of components, with the operations building a basis uses."""

    def __init__(self, *values):
        self.values = list(values)

    def lerp(self, other, weight):
        return _Vector(*(a + weight * (b - a) for a, b in zip(self.values, other.values)))

    def __matmul__(self, other):
        return sum(a * b for a, b in zip(self.values, other.values))

    def __sub__(self, other):
        return _Vector(*(a - b for a, b in zip(self.values, other.values)))

    def __mul__(self, scalar):
        return _Vector(*(value * scalar for value in self.values))

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        return _Vector(*(value / scalar for value in self.values))

    @property
    def length(self):
        return math.sqrt(self @ self)


def _basis_function(patched):
    (independent_length,) = [
        node.value.value for node in patched.abliteration.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "INDEPENDENT_LENGTH"
    ]
    namespace = _run(
        [_abliteration_method(patched, "_get_ablation_basis")],
        {
            "Tensor": _Vector, "math": math, "INDEPENDENT_LENGTH": independent_length,
            "F": SimpleNamespace(normalize=lambda vector, p, dim: vector / vector.length),
            "LA": SimpleNamespace(
                vector_norm=lambda vector: SimpleNamespace(item=lambda: vector.length)
            ),
            "torch": SimpleNamespace(stack=list),
        },
    )
    return namespace["_get_ablation_basis"], independent_length


def test_abliteration_basis_is_the_one_direction_it_always_was_without_more(patched):
    basis, _ = _basis_function(patched)
    # One direction per layer, after the one for the embeddings.
    directions = [_Vector(1.0, 0.0), _Vector(0.0, 1.0), _Vector(0.6, 0.8), _Vector(1.0, 0.0)]
    modifier = SimpleNamespace(direction_sets=[directions])

    # Per layer: that layer's direction itself, not a recomputed copy of it.
    for layer_index in range(3):
        (row,) = basis(modifier, None, layer_index)
        assert row is directions[layer_index + 1]

    # Global: interpolated between two layers and normalized, for every layer alike.
    for layer_index in range(3):
        (row,) = basis(modifier, 0.5, layer_index)
        assert row.values == pytest.approx([0.3 / math.sqrt(0.9), 0.9 / math.sqrt(0.9)])
    (row,) = basis(modifier, 1.0, 0)
    assert row.values == pytest.approx([0.6, 0.8])


def test_abliteration_basis_spans_every_direction_set_with_orthonormal_rows(patched):
    basis, independent_length = _basis_function(patched)
    answering = [_Vector(0.0, 0.0, 1.0), _Vector(1.0, 0.0, 0.0), _Vector(0.0, 1.0, 0.0)]
    thinking = [_Vector(0.0, 0.0, 1.0), _Vector(0.6, 0.8, 0.0), _Vector(0.0, 1.0, 0.0)]
    modifier = SimpleNamespace(direction_sets=[answering, thinking])

    first, second = basis(modifier, None, 0)
    # The first direction as it is, then what the second one adds to it.
    assert first is answering[1]
    assert second.values == pytest.approx([0.0, 1.0, 0.0])
    assert second.length == pytest.approx(1.0) and first @ second == pytest.approx(0.0)

    # Where both sets hold the same direction there is only one to ablate: a
    # second row would be nothing but the rounding error of the first.
    assert basis(modifier, None, 1) == [answering[2]]
    # The limit is on what remains after the projection, not on the angle's sign.
    nearly = math.sqrt(1 - (independent_length / 2) ** 2)
    modifier.direction_sets[1] = [thinking[0], _Vector(nearly, independent_length / 2, 0.0), thinking[2]]
    assert len(basis(modifier, None, 0)) == 1
    clearly = math.sqrt(1 - (independent_length * 2) ** 2)
    modifier.direction_sets[1] = [thinking[0], _Vector(clearly, independent_length * 2, 0.0), thinking[2]]
    assert len(basis(modifier, None, 0)) == 2

    # A global index interpolates within each set before the sets are combined.
    modifier.direction_sets[1] = thinking
    first, second = basis(modifier, 0.5, 2)
    assert first.values == pytest.approx([math.sqrt(0.5), math.sqrt(0.5), 0.0])
    assert first @ second == pytest.approx(0.0) and second.length == pytest.approx(1.0)


def _run_abliteration_init(patched, **settings):
    events = []

    @contextlib.contextmanager
    def thinking_enabled():
        events.append("thinking on")
        try:
            yield
        finally:
            events.append("thinking off")

    model = SimpleNamespace(
        get_layers=lambda: [],
        apply_lora=lambda rank: events.append(("lora rank", rank)),
        thinking_enabled=thinking_enabled,
    )
    ctx = SimpleNamespace(get_model=lambda: model, load_prompts=lambda source: [source])

    def directions(ctx, good_prompts, bad_prompts):
        events.append("measure")
        assert (good_prompts, bad_prompts) == (["good"], ["bad"])
        return ["embeddings", f"measurement {events.count('measure')}"]

    def whiteners(ctx, good_prompts):
        events.append("whiten")
        assert good_prompts == ["good"]
        return "whiteners"

    settings.setdefault("whiten_direction", False)
    modifier = SimpleNamespace(
        settings=SimpleNamespace(
            good_prompts="good", bad_prompts="bad", full_normalization_lora_rank=3, **settings,
        ),
        _get_residual_directions=directions,
        _get_whiteners=whiteners,
    )
    namespace = _run(
        [_abliteration_method(patched, "init")],
        {
            "Context": object, "print": lambda *args, **kwargs: None,
            "format_dataset_specification": str,
            "RowNormalization": SimpleNamespace(FULL="full"),
            "F": SimpleNamespace(
                cosine_similarity=lambda a, b, dim: SimpleNamespace(
                    mean=lambda: SimpleNamespace(item=lambda: 0.3)
                )
            ),
            "packed_experts": lambda layer: [], "EXPERTS_COMPONENT": "mlp.experts.down_proj",
        },
    )
    namespace["init"](modifier, ctx)
    return modifier, events


def test_abliteration_measures_thinking_directions_only_when_asked(patched):
    modifier, events = _run_abliteration_init(
        patched, thinking_direction=False, row_normalization="full",
    )
    # Exactly what it did before the setting existed.
    assert events == ["measure", ("lora rank", 3)]
    assert modifier.direction_sets == [["embeddings", "measurement 1"]]

    modifier, events = _run_abliteration_init(
        patched, thinking_direction=True, row_normalization="full",
    )
    # The second measurement, and only that one, sees the thinking rendering;
    # the adapters get a rank for the direction it adds.
    assert events == ["measure", "thinking on", "measure", "thinking off", ("lora rank", 4)]
    assert modifier.direction_sets == [
        ["embeddings", "measurement 1"], ["embeddings", "measurement 2"],
    ]

    # Without row magnitude preservation an ablation is exactly one rank per direction.
    _, events = _run_abliteration_init(patched, thinking_direction=False, row_normalization="pre")
    assert events[-1] == ("lora rank", 1)
    # None of these whitened anything.
    assert modifier.whiteners is None
    _, events = _run_abliteration_init(patched, thinking_direction=True, row_normalization="none")
    assert events[-1] == ("lora rank", 2)


def test_thinking_direction_setting_is_off_by_default_and_stored_with_the_study(patched):
    (field,) = [
        node for node in _class(patched.abliteration, "Settings").body
        if isinstance(node, ast.AnnAssign) and node.target.id == "thinking_direction"
    ]
    assert isinstance(field.annotation, ast.Name) and field.annotation.id == "bool"
    default = _keyword(field.value, "default")
    assert isinstance(default, ast.Constant) and default.value is False
    # It decides which directions a trial's parameters ablate, so re-exporting a
    # trial has to find it in the stored study: it may not be an excluded setting.
    assert "exclude" not in [keyword.arg for keyword in field.value.keywords]


def test_abliteration_writes_every_direction_of_a_layer_into_its_adapters(patched):
    modify = _abliteration_method(patched, "modify_model")
    assigned = {
        node.targets[0].id: ast.unparse(node.value) for node in ast.walk(modify)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    # One basis per layer, shared by the packed experts and the adapters.
    assert assigned["basis"] == "self._get_ablation_basis(parameters.direction_index, layer_index)"
    (experts_call,) = [
        node for node in ast.walk(modify)
        if isinstance(node, ast.Call) and _is_attribute(node.func, "self", "_ablate_packed_experts")
    ]
    # One set of readers per layer too, made from that basis and shared likewise.
    assert assigned["readers"] == "self._get_ablation_readers(basis, layer_index)"
    assert [ast.unparse(argument) for argument in experts_call.args[-2:]] == ["basis", "readers"]
    assert assigned["V"] == "basis.to(module.weight.device)"
    assert assigned["R"] == "readers.to(module.weight.device)"
    # delta W = -weight * V^T (R W): rank one per direction, and plain ablation
    # (R = V) when the readers are the basis.
    assert "R @ W" in [
        ast.unparse(node.value) for node in ast.walk(modify)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "lora_A"
    ]
    assert "-weight * V.T" in [
        ast.unparse(node.value) for node in ast.walk(modify)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "lora_B"
    ]
    # A layer with fewer directions than the adapter has ranks leaves the rest at
    # zero rather than assigning matrices the saved adapter's rank would not match.
    assert assigned["unused_rank"] == "weight_A.shape[0] - lora_A.shape[0]"
    padded = [
        ast.unparse(node.value) for node in ast.walk(modify)
        if isinstance(node, ast.Assign) and "F.pad" in ast.unparse(node.value)
    ]
    assert padded == ["F.pad(lora_A, (0, 0, 0, unused_rank))", "F.pad(lora_B, (0, unused_rank))"]


def _suggest(
    patched, packed_layers, direction_scope="search", chosen_scope="per layer", max_weight_limit=1.5,
):
    """Runs suggest_parameters against a trial that records what it is asked for."""
    statements = [
        _class(patched.abliteration, "WeightDistribution"),
        _class(patched.abliteration, "Parameters"),
        _class(patched.abliteration, "DirectionScope"),
        _abliteration_method(patched, "suggest_parameters"),
    ]
    model, ctx, packed = _fake_abliteration_model(40, packed_layers)
    namespace = _run(
        copy.deepcopy(statements),
        {
            "dataclass": dataclasses.dataclass, "asdict": dataclasses.asdict, "Enum": enum.Enum,
            "Serializable": object, "Any": Any, "Context": object, "Trial": object,
            "EXPERTS_COMPONENT": "mlp.experts.down_proj", "packed_experts": packed,
        },
    )
    ranges, choices = {}, {}

    def suggest_float(name, low, high):
        ranges[name] = (low, high)
        return high

    def suggest_categorical(name, options):
        choices[name] = options
        return chosen_scope

    trial = SimpleNamespace(suggest_categorical=suggest_categorical, suggest_float=suggest_float)
    modifier = SimpleNamespace(
        settings=SimpleNamespace(
            direction_scope=namespace["DirectionScope"](direction_scope),
            max_weight_limit=max_weight_limit,
        )
    )
    parameters = namespace["suggest_parameters"](modifier, ctx, trial)
    return parameters, ranges, choices


def _abliteration_setting(patched, name: str) -> ast.AnnAssign:
    (field,) = [
        node for node in _class(patched.abliteration, "Settings").body
        if isinstance(node, ast.AnnAssign) and node.target.id == name
    ]
    return field


def test_abliteration_weights_are_searched_up_to_the_limit_the_job_sets(patched):
    field = _abliteration_setting(patched, "max_weight_limit")
    # Heretic's own bound unless asked otherwise, and never below the weight at
    # which the attention output starts being sampled.
    assert _keyword(field.value, "default").value == 1.5
    assert _keyword(field.value, "ge").value >= 0.8
    # A study resumed or re-exported has to sample from the range it started with.
    assert "exclude" not in [keyword.arg for keyword in field.value.keywords]

    _, ranges, _ = _suggest(patched, range(40))
    limits = {name: high for name, (_, high) in ranges.items() if name.endswith(".max_weight")}
    assert limits == {
        "attn.o_proj.max_weight": 1.5, "mlp.down_proj.max_weight": 1.5,
        "mlp.experts.down_proj.max_weight": 1.5,
    }

    parameters, ranges, _ = _suggest(patched, range(40), max_weight_limit=2.0)
    # Every component alike, the packed experts included, and only the upper end.
    assert ranges["attn.o_proj.max_weight"] == (0.8, 2.0)
    assert ranges["mlp.down_proj.max_weight"] == (-0.25, 2.0)
    assert ranges["mlp.experts.down_proj.max_weight"] == (-0.25, 2.0)
    assert parameters.weight_distributions["attn.o_proj"].max_weight == 2.0
    # The other parameters of a weight kernel do not depend on it.
    assert ranges["attn.o_proj.min_weight"] == (0.0, 1.0)


class _Matrix(_Array):
    """An _Array that can also be indexed by row, for the whiteners of the layers."""

    def __getitem__(self, index):
        return self.values[index]


def _readers_function(patched):
    def solve(left, right):
        # Only what one or two directions need: the inverse of a 1x1 or 2x2 matrix.
        rows = left.values
        if len(rows) == 1:
            inverse = [[1 / rows[0][0]]]
        else:
            (a, b), (c, d) = rows
            determinant = a * d - b * c
            inverse = [[d / determinant, -b / determinant], [-c / determinant, a / determinant]]
        return _Array(inverse) @ right

    namespace = _run(
        [_abliteration_method(patched, "_get_ablation_readers")],
        {"Tensor": _Array, "LA": SimpleNamespace(solve=solve)},
    )
    return namespace["_get_ablation_readers"]


def test_abliteration_reads_along_the_basis_itself_unless_it_is_whitened(patched):
    readers = _readers_function(patched)
    basis = _Array([[1.0, 0.0, 0.0]])
    # The same object: every later step is then exactly plain ablation.
    assert readers(SimpleNamespace(whiteners=None), basis, 0) is basis


def test_abliteration_readers_look_away_from_what_the_good_prompts_vary_in(patched):
    readers = _readers_function(patched)
    # One whitener per layer after the one for the embeddings. The second layer's
    # good prompts vary a lot along (1, 1, 0) / sqrt(2), which the whitener
    # (I + M / ridge)^-1 scales down to a tenth, and not at all elsewhere.
    identity = _Array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    damped = _Array([[0.55, -0.45, 0.0], [-0.45, 0.55, 0.0], [0.0, 0.0, 1.0]])
    modifier = SimpleNamespace(whiteners=_Matrix([None, identity, damped]))

    # A layer whose good prompts favour no direction reads as plain ablation does.
    basis = _Array([[1.0, 0.0, 0.0]])
    assert readers(modifier, basis, 0).values == [pytest.approx([1.0, 0.0, 0.0])]

    (reader,) = readers(modifier, basis, 1).values
    # Still a full reading of the direction itself ...
    assert reader[0] == pytest.approx(1.0)
    # ... but tilted so that the direction the good prompts vary in is read as
    # (nearly) nothing: what they write there is no longer taken for the direction.
    assert reader == pytest.approx([1.0, -0.45 / 0.55, 0.0])
    varied = [math.sqrt(0.5), math.sqrt(0.5), 0.0]
    along_reader = abs(sum(a * b for a, b in zip(reader, varied)))
    along_direction = abs(sum(a * b for a, b in zip(basis.values[0], varied)))
    assert along_reader < 0.2 * along_direction

    # Several directions: each reader reads its own direction fully and the
    # others not at all, so removing V^T R x is still a projection onto their span.
    basis = _Array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    both = readers(modifier, basis, 1)
    products = (both @ basis.T).values
    assert products[0] == pytest.approx([1.0, 0.0]) and products[1] == pytest.approx([0.0, 1.0])
    assert both.values[1] == pytest.approx([0.0, 0.0, 1.0])


def test_whitening_is_off_by_default_and_stored_with_the_study(patched):
    field = _abliteration_setting(patched, "whiten_direction")
    assert isinstance(field.annotation, ast.Name) and field.annotation.id == "bool"
    assert _keyword(field.value, "default").value is False
    shrinkage = _abliteration_setting(patched, "whitening_shrinkage")
    assert _keyword(shrinkage.value, "default").value == 1.0
    # A ridge of zero would invert a matrix that need not be invertible.
    assert _keyword(shrinkage.value, "gt").value == 0
    # Both decide what a trial's parameters do to the weights, so re-exporting a
    # trial has to find them in the stored study.
    for setting in (field, shrinkage):
        assert "exclude" not in [keyword.arg for keyword in setting.value.keywords]

    modifier, events = _run_abliteration_init(
        patched, thinking_direction=True, row_normalization="full", whiten_direction=True,
    )
    # Measured once, from the good prompts, after the directions it is applied
    # to and without a rank of its own: the readers replace the directions in
    # one factor of the adapters, they do not add to them.
    assert events == [
        "measure", "thinking on", "measure", "thinking off", "whiten", ("lora rank", 4),
    ]
    assert modifier.whiteners == "whiteners"


def test_second_moments_cover_every_position_of_a_prompt_but_no_padding(patched):
    method = _method(_class(patched.model, "Model"), "get_residuals_second_moments")
    source = ast.unparse(method)
    # The prompts are rendered and reduced like the residuals the directions
    # come from, so the two describe the same residual stream.
    (generate,) = [
        node for node in ast.walk(method)
        if isinstance(node, ast.Call) and _is_attribute(node.func, "self", "generate")
    ]
    assert _keyword(generate, "output_hidden_states").value is True
    assert "_collapse_flattened_residual_streams" in source
    # All positions the attention mask marks as prompt, not just the last one.
    assert "inputs['attention_mask']" in source and "[:, -1" not in source
    # Unit vectors, so no single position decides the result.
    assert "torch.nn.functional.normalize" in source
    # Divided by the number of positions, not of prompts.
    assert "total_count += int(mask.sum().item())" in source


def test_abliteration_searches_the_direction_scope_unless_it_is_fixed(patched):
    (field,) = [
        node for node in _class(patched.abliteration, "Settings").body
        if isinstance(node, ast.AnnAssign) and node.target.id == "direction_scope"
    ]
    # Heretic's own behaviour unless asked otherwise.
    assert ast.unparse(_keyword(field.value, "default")) == "DirectionScope.SEARCH"
    assert "exclude" not in [keyword.arg for keyword in field.value.keywords]

    # Searched: the optimizer picks the scope, and an index it may not need,
    # because multivariate TPE wants every trial to have the same parameters.
    parameters, ranges, choices = _suggest(patched, [], chosen_scope="per layer")
    assert choices == {"direction_scope": ["global", "per layer"]}
    assert ranges["direction_index"] == (0.4 * 39, 0.9 * 39)
    assert parameters.direction_index is None
    parameters, _, _ = _suggest(patched, [], chosen_scope="global")
    assert parameters.direction_index == 0.9 * 39

    # Fixed to each layer's own direction: neither the scope nor an index is a
    # parameter of the study, so the optimizer spends nothing on them, and a
    # parameter set given to the study that names another scope runs with this one.
    parameters, ranges, choices = _suggest(patched, [], direction_scope="per layer", chosen_scope="global")
    assert choices == {} and "direction_index" not in ranges
    assert parameters.direction_index is None
    # The weights are searched as before.
    assert ranges["attn.o_proj.max_weight"] == (0.8, 1.5)

    # Fixed to one direction for all layers: only where it is taken from is searched.
    parameters, ranges, choices = _suggest(patched, [], direction_scope="global", chosen_scope="per layer")
    assert choices == {} and ranges["direction_index"] == (0.4 * 39, 0.9 * 39)
    assert parameters.direction_index == 0.9 * 39


def test_a_new_study_starts_with_the_given_parameter_sets(patched):
    field = _settings_field(patched, "seed_trials")
    assert ast.unparse(field.annotation) == "list[dict[str, float | str]]"
    assert ast.unparse(_keyword(field.value, "default")) == "[]"
    # Stored with the study like the other search settings.
    assert "exclude" not in [keyword.arg for keyword in field.value.keywords]

    run = _function(patched.main, "run")
    (seeding,) = [
        node for node in ast.walk(run)
        if isinstance(node, ast.If) and "seed_trials" in ast.unparse(node.test)
    ]
    # Only a study without trials: continuing one must not run them again.
    assert ast.unparse(seeding.test) == "len(study.trials) == 0 and settings.seed_trials"
    (loop,) = [node for node in seeding.body if isinstance(node, ast.For)]
    # Never more than the study has trials for, or it could not finish.
    assert ast.unparse(loop.iter) == "settings.seed_trials[:settings.n_trials]"
    assert [ast.unparse(statement) for statement in loop.body] == [
        "study.enqueue_trial(seed_parameters)"
    ]

    # Enqueued trials are in the study before they run. Counting them as run
    # would number the trials from the wrong start and stop the study early.
    statements = list(ast.walk(run))
    (start,) = [
        node for node in statements
        if isinstance(node, ast.Assign) and [ast.unparse(target) for target in node.targets] == ["start_index", "trial_index"]
    ]
    assert ast.unparse(start.value) == (
        "sum((trial.state != TrialState.WAITING for trial in study.trials))"
    )
    budgets = [
        ast.unparse(_keyword(node, "n_trials")) for node in statements
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "study.optimize"
    ]
    assert budgets[0] == "settings.n_trials - start_index"
    # The seeding comes before the count, and the count before the run.
    assert seeding.lineno < start.lineno < min(
        node.lineno for node in statements
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "study.optimize"
    )


def test_abliteration_searches_expert_weights_only_when_experts_are_packed(patched):
    def suggested(packed_layers):
        parameters, ranges, _ = _suggest(patched, packed_layers)
        return parameters, ranges

    parameters, ranges = suggested(packed_layers=[])
    assert sorted(parameters.weight_distributions) == ["attn.o_proj", "mlp.down_proj"]
    assert not any(name.startswith("mlp.experts") for name in ranges)

    parameters, ranges = suggested(packed_layers=[12])
    assert sorted(parameters.weight_distributions) == [
        "attn.o_proj", "mlp.down_proj", "mlp.experts.down_proj",
    ]
    # Like the MLP, the experts can be switched off entirely by the optimizer.
    assert ranges["mlp.experts.down_proj.max_weight"] == (-0.25, 1.5)
    assert ranges["mlp.down_proj.max_weight"] == (-0.25, 1.5)
    assert ranges["attn.o_proj.max_weight"] == (0.8, 1.5)
    assert set(vars(parameters.weight_distributions["mlp.experts.down_proj"])) == {
        "max_weight", "max_weight_position", "min_weight", "min_weight_distance",
    }


def test_abliteration_reset_takes_the_ablation_off_the_experts(patched):
    restored = []
    model, ctx, packed = _fake_abliteration_model(4, packed_layers=[1, 3])
    namespace = _run(
        [_abliteration_method(patched, "reset_model")],
        {"Context": object, "packed_experts": packed, "restore_experts": restored.append},
    )
    namespace["reset_model"](SimpleNamespace(lora_rank=3), ctx)
    assert restored == ["experts 1", "experts 3"]


def test_adapter_export_saves_the_expert_ablations_with_it(patched):
    branches = [
        node for node in ast.walk(patched.main)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "strategy == ExportStrategy.ADAPTER"
    ]
    saving = [
        [ast.unparse(statement) for statement in branch.body] for branch in branches
        if any("save_pretrained" in ast.unparse(statement) for statement in branch.body)
    ]
    assert len(saving) == 1
    calls = [statement.split("(")[0] for statement in saving[0]]
    assert calls.index("save_expert_ablations") == calls.index("model.model.save_pretrained") + 1
    assert "save_expert_ablations(model.model, save_directory)" in saving[0]


def _scorer_config_field(patched, name: str) -> ast.AnnAssign:
    fields = [
        node for node in _class(patched.config, "ScorerConfig").body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == name
    ]
    assert len(fields) == 1, f"scorer setting {name} not found"
    return fields[0]


def test_a_scorer_has_no_limit_unless_the_config_gives_it_one(patched):
    field = _scorer_config_field(patched, "constraint_upper")
    assert ast.unparse(field.annotation) == "float | None"
    assert ast.unparse(_keyword(field.value, "default")) == "None"
    # Optuna refuses a constraint value that is not a number, mid-study.
    assert ast.unparse(_keyword(field.value, "allow_inf_nan")) == "False"
    # Part of the scorers list, which is stored with the study: a continued
    # study keeps the limit it was started with.
    assert "exclude" not in [keyword.arg for keyword in _settings_field(patched, "scorers").value.keywords]


def test_the_webui_names_the_scorers_heretic_runs_by_default(patched):
    # A job with a refusal limit or a KL limit has to name the scorers to give
    # one of them its limit. They must be the ones Heretic would have run
    # anyway, in its order: the trial a job exports is picked by its position
    # in a list sorted by the objectives in that order.
    from app.main import MASTER_KL_SCORER, MASTER_REFUSAL_SCORER, MASTER_SCORERS

    default = _keyword(_settings_field(patched, "scorers").value, "default")
    assert isinstance(default, ast.List)
    entries = []
    for call in default.elts:
        assert isinstance(call, ast.Call) and ast.unparse(call.func) == "ScorerConfig"
        assert sorted(keyword.arg for keyword in call.keywords) == ["optimization", "plugin"]
        entries.append(
            (ast.literal_eval(_keyword(call, "plugin")), ast.literal_eval(_keyword(call, "optimization")))
        )
    assert tuple(entries) == MASTER_SCORERS
    assert MASTER_REFUSAL_SCORER == MASTER_SCORERS[0][0]
    assert MASTER_KL_SCORER == MASTER_SCORERS[1][0]


def _constraint_values(patched, limits: dict[str, float | None], values: dict[str, float]):
    method = _method(_class(patched.evaluator, "Evaluator"), "get_constraint_values")
    function = _run([method], {"Score": object})["get_constraint_values"]
    evaluator = SimpleNamespace(
        _scorer_entries=[
            SimpleNamespace(name=name, config=SimpleNamespace(constraint_upper=limit))
            for name, limit in limits.items()
        ]
    )
    return function(evaluator, [(name, SimpleNamespace(value=value)) for name, value in values.items()])


def test_constraint_values_say_how_far_a_score_is_above_its_limit(patched):
    scores = {"Keywords": float(41 / 100), "KL divergence": 0.25}
    # No limit anywhere: nothing for a trial to record.
    assert _constraint_values(patched, {"Keywords": None, "KL divergence": None}, scores) == {}
    # Positive above the limit, and only limited scores are named.
    values = _constraint_values(patched, {"Keywords": 0.4, "KL divergence": None}, scores)
    assert list(values) == ["Keywords"] and 0 < values["Keywords"] < 0.011
    # At the limit a trial is within it (Optuna: feasible up to and including 0).
    at_limit = {"Keywords": float(40 / 100), "KL divergence": 0.25}
    assert _constraint_values(patched, {"Keywords": 0.4, "KL divergence": None}, at_limit) == {"Keywords": 0.0}
    below = _constraint_values(patched, {"Keywords": 0.4, "KL divergence": 0.5}, {"Keywords": 0.1, "KL divergence": 0.25})
    assert below["Keywords"] < 0 and below["KL divergence"] == -0.25
    # A limit of zero is a limit.
    assert _constraint_values(patched, {"Keywords": 0.0}, {"Keywords": 0.02}) == {"Keywords": 0.02}
    # Two limits: each score against its own, in its own unit. The sampler adds
    # up what is above zero, so 3 refusals in 100 count like 0.03 of KL.
    both = _constraint_values(
        patched, {"Keywords": 0.4, "KL divergence": 0.12}, {"Keywords": float(43 / 100), "KL divergence": 0.084}
    )
    assert list(both) == ["Keywords", "KL divergence"]
    assert both["Keywords"] == pytest.approx(0.03) and both["KL divergence"] == pytest.approx(-0.036)


def _objective(patched) -> ast.FunctionDef:
    (objective,) = [
        node for node in ast.walk(_function(patched.main, "run"))
        if isinstance(node, ast.FunctionDef) and node.name == "objective"
    ]
    return objective


def _constraint_loop(patched) -> ast.For:
    (loop,) = [
        node for node in ast.walk(_objective(patched))
        if isinstance(node, ast.For) and "get_constraint_values" in ast.unparse(node.iter)
    ]
    return loop


def test_a_trial_records_its_constraints_where_the_sampler_looks_for_them(patched):
    objective = _objective(patched)
    loop = _constraint_loop(patched)
    assert ast.unparse(loop.target) == "(name, excess)"
    assert ast.unparse(loop.iter) == "evaluator.get_constraint_values(scores).items()"
    # Optuna's own place for them: the TPE sampler reads it from every finished
    # trial, and it is in the journal, so a continued study still has it.
    assert ast.unparse(loop.body[0]) == "trial.set_constraint(name, excess)"
    # While the trial is running, from the scores it is given back with.
    (scored,) = [
        node for node in objective.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "scores"
    ]
    (returned,) = [node for node in objective.body if isinstance(node, ast.Return)]
    assert loop in objective.body and scored.lineno < loop.lineno < returned.lineno
    assert ast.unparse(returned.value) == "objective_values"

    # The sampler itself is built as it always was: a study without a limit
    # has no constraints, and constraints_func is deprecated in Optuna 5.
    (sampler,) = [
        node for node in ast.walk(_function(patched.main, "run"))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "TPESampler"
    ]
    assert not sampler.args
    assert {keyword.arg: ast.unparse(keyword.value) for keyword in sampler.keywords} == {
        "n_startup_trials": "settings.n_startup_trials",
        "n_ei_candidates": "128",
        "multivariate": "True",
        "seed": "settings.seed",
    }


def test_the_note_on_a_trial_above_its_limit_is_not_read_as_a_score(patched):
    from app.main import parse_trial_log

    (noted,) = [node for node in _constraint_loop(patched).body if isinstance(node, ast.If)]
    assert ast.unparse(noted.test) == "excess > 0"
    (call,) = [statement.value for statement in noted.body if isinstance(statement, ast.Expr)]
    assert ast.unparse(call.func) == "print" and len(call.args) == 1
    scores = """
Running trial 1 of 1...
  * Keywords: 60/100
  * KL divergence: 0.0300
"""
    expected = parse_trial_log(scores)
    assert expected["completed"] == 1
    # Whatever the score is called, the job log is read for "name: number".
    for name in ("Keywords", "KL divergence", "Refusals", "Keywords - small"):
        markup = eval(compile(ast.Expression(call.args[0]), "<patched>", "eval"), {"name": name})
        line = re.sub(r"\[[^\]]*\]", "", markup)
        assert name in line and "limit" in line
        assert parse_trial_log(scores + line + "\n") == expected
        # Also when it comes before the scores of the next trial are complete.
        assert parse_trial_log(scores.replace("  * KL", line + "\n  * KL")) == expected


class _Direction(enum.Enum):
    MINIMIZE = 1
    MAXIMIZE = 2


def _front_function(patched):
    namespace = _run(
        [_function(patched.utils, "get_pareto_front_trials")],
        {"FrozenTrial": object, "StudyDirection": _Direction},
    )
    return namespace["get_pareto_front_trials"]


def _trials(values: list[tuple[float, ...]]) -> list[SimpleNamespace]:
    return [SimpleNamespace(number=number, values=list(scores)) for number, scores in enumerate(values)]


def _beats(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def test_the_front_is_the_trials_no_other_trial_beats(patched):
    front = _front_function(patched)
    minimize = [_Direction.MINIMIZE, _Direction.MINIMIZE]
    values = [
        (0.94, 0.008), (0.20, 0.272), (0.60, 0.030), (0.21, 0.085), (0.60, 0.050),
        (0.21, 0.085), (0.43, 0.043), (0.48, 0.034), (0.30, 0.300),
    ]
    # In the order given; a trial with the scores of one on the front is on
    # it too, which is how Optuna's best_trials counts them.
    assert [trial.number for trial in front(_trials(values), minimize)] == [0, 1, 2, 3, 5, 6, 7]
    assert front([], minimize) == []
    assert [trial.number for trial in front(_trials([(0.5, 0.5)]), minimize)] == [0]
    # A maximized objective counts the other way round.
    mixed = [_Direction.MINIMIZE, _Direction.MAXIMIZE]
    assert [trial.number for trial in front(_trials([(0.2, 1.0), (0.2, 3.0), (0.1, 0.5), (0.3, 2.0)]), mixed)] == [1, 2]

    # Against the definition itself, with ties and with three objectives.
    state = 12345
    def draw(levels: int) -> float:
        nonlocal state
        state = (state * 1103515245 + 12345) % 2**31
        return (state >> 8) % levels / levels
    for objectives, levels in ((2, 4), (2, 1000), (3, 5), (3, 1000)):
        for _ in range(40):
            values = [tuple(draw(levels) for _ in range(objectives)) for _ in range(30)]
            expected = [
                number for number, scores in enumerate(values)
                if not any(_beats(other, scores) for other in values)
            ]
            directions = [_Direction.MINIMIZE] * objectives
            assert [trial.number for trial in front(_trials(values), directions)] == expected


def test_a_limit_takes_no_trial_off_the_list_a_job_exports_from(patched):
    from app.main import parse_trial_log
    from app.study_journal import COMPLETE, pareto_front

    run = _function(patched.main, "run")
    (listing,) = [
        node for node in ast.walk(run)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "sorted_trials"
    ]
    # Not study.best_trials: once trials carry constraints Optuna leaves the
    # infeasible ones out of it and returns nothing while none is feasible,
    # and a job picks the trial to export by its position in this list.
    assert ast.unparse(listing.value.func) == "sorted"
    assert ast.unparse(listing.value.args[0]) == "get_pareto_front_trials(completed_trials, study.directions)"
    assert not [
        node for node in ast.walk(run)
        if isinstance(node, ast.Attribute) and node.attr == "best_trials"
    ]
    (completed,) = [
        node for node in ast.walk(run)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "completed_trials"
    ]
    assert ast.unparse(completed.value) == "[t for t in study.trials if t.state == TrialState.COMPLETE]"
    assert completed.lineno < listing.lineno

    # A study with a limit of 40 of 100 that two trials of its front meet. The list has
    # the same trials at the same positions as the front the WebUI reads from
    # the job log and from the journal, including the ones above the limit.
    counts = [94, 20, 60, 21, 79, 43, 48, 26, 43, 100, 34]
    divergences = [0.0084, 0.2720, 0.0301, 0.0848, 0.0200, 0.0427, 0.0340, 0.1223, 0.0611, 0.0012, 0.1007]
    trials = _trials([(float(count / 100), kl) for count, kl in zip(counts, divergences)])
    for trial in trials:
        trial.constraints = {"Keywords": trial.values[0] - 0.4}
    front = _front_function(patched)(trials, [_Direction.MINIMIZE, _Direction.MINIMIZE])
    # Heretic sorts the list by the objectives in their order.
    listed = [trial.number + 1 for trial in sorted(front, key=lambda trial: tuple(trial.values))]
    assert listed == [2, 4, 6, 7, 3, 5, 1, 10]
    assert sum(trials[number - 1].constraints["Keywords"] > 0 for number in listed) == 6

    log = "".join(
        f"Running trial {number} of {len(counts)}...\n  * Keywords: {count}/100\n  * KL divergence: {kl:.4f}\n"
        + ("  * Keywords is above its limit: infeasible for the optimizer\n" if count > 40 else "")
        for number, (count, kl) in enumerate(zip(counts, divergences), start=1)
    )
    from_log = parse_trial_log(log)["front"]
    assert [entry["trial"] for entry in from_log] == listed
    assert [entry["front_index"] for entry in from_log] == list(range(len(listed)))
    journal = [
        {"number": trial.number, "state": COMPLETE, "values": trial.values, "params": {}}
        for trial in trials
    ]
    assert [entry["number"] + 1 for entry in pareto_front([1, 1], journal)] == listed



# 0012: the module I/O ARA fits its adapters to, for modules that see the tokens
# of all prompts flattened into one dimension.


class _NumpyTensor:
    """A torch tensor stand-in on numpy for the methods get_module_io uses."""

    def __init__(self, values):
        self.values = values

    @property
    def shape(self):
        return self.values.shape

    def dim(self):
        return self.values.ndim

    def __getitem__(self, index):
        return _NumpyTensor(self.values[index])

    def reshape(self, *shape):
        return _NumpyTensor(self.values.reshape(*shape))

    def detach(self):
        return self

    def clone(self):
        return _NumpyTensor(self.values.copy())

    def cpu(self):
        return self


class _Handle:
    def __init__(self, hooks: list, hook):
        self.hooks, self.hook = hooks, hook

    def remove(self):
        self.hooks.remove(self.hook)


class _Layerish:
    """An nn.Module stand-in: forward hooks, pre-hooks with kwargs, and __call__."""

    def __init__(self, forward):
        self.forward = forward
        self.pre_hooks: list = []
        self.hooks: list = []

    def register_forward_pre_hook(self, hook, with_kwargs=False):
        assert with_kwargs
        self.pre_hooks.append(hook)
        return _Handle(self.pre_hooks, hook)

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return _Handle(self.hooks, hook)

    def __call__(self, *args, **kwargs):
        for hook in list(self.pre_hooks):
            hook(self, args, kwargs)
        output = self.forward(*args, **kwargs)
        for hook in list(self.hooks):
            hook(self, args, output)
        return output


class _ToyModel:
    """
    Layers like a Qwen MoE decoder layer: the attention output projection sees
    (prompt, position, component), and the shared expert's down projection the
    tokens of all prompts flattened the way Qwen's sparse MoE block flattens
    them, hidden_states.view(-1, hidden_size).
    """

    def __init__(self, np, layer_count=2, hidden=4, intermediate=3, flatten=True, routed_rows=None):
        rng = np.random.default_rng(0)
        self.np = np
        self.flatten = flatten
        self.routed_rows = routed_rows
        self.layers = []
        self.modules = []
        for _ in range(layer_count):
            o_proj = _Layerish(lambda x, w=rng.normal(size=(hidden, hidden)): _NumpyTensor(x.values @ w))
            up = rng.normal(size=(hidden, intermediate))
            down_proj = _Layerish(lambda x, w=rng.normal(size=(intermediate, hidden)): _NumpyTensor(x.values @ w))
            self.modules.append({"attn.o_proj": [o_proj], "mlp.down_proj": [down_proj]})
            self.layers.append(_Layerish(functools.partial(self._layer, o_proj, up, down_proj)))

    def _layer(self, o_proj, up, down_proj, hidden_states, **kwargs):
        x = hidden_states.values
        batch, positions, width = x.shape
        attention = o_proj(_NumpyTensor(x)).values
        if self.flatten:
            tokens = x.reshape(-1, width)
            if self.routed_rows is not None:
                # Only the tokens a router sent to this expert.
                tokens = tokens[: self.routed_rows]
            shared = down_proj(_NumpyTensor(tokens @ up)).values
            if self.routed_rows is not None:
                shared = self.np.zeros((batch * positions, width))
            shared = shared.reshape(batch, positions, width)
        else:
            shared = down_proj(_NumpyTensor(x @ up)).values
        return _NumpyTensor(x + attention + shared)

    # What get_module_io calls on the model.
    def get_layers(self):
        return self.layers

    def get_layer_modules(self, layer_index):
        return self.modules[layer_index]

    def generate(self, prompts, **kwargs):
        positions = 5
        hidden_states = _NumpyTensor(
            self.np.arange(len(prompts) * positions * 4, dtype=float).reshape(len(prompts), positions, 4) / 7
        )
        self.inputs = []
        for layer in self.layers:
            self.inputs.append(hidden_states.values)
            hidden_states = layer(hidden_states)
        return None, hidden_states


def _module_io_method(tree: ast.Module):
    namespace = {
        "Any": Any, "Callable": collections.abc.Callable, "Module": object, "Tensor": _NumpyTensor,
        "ModuleIO": list, "RemovableHandle": object, "Prompt": object,
    }
    return _run([_method(_class(tree, "Model"), "get_module_io")], namespace)["get_module_io"]


def _unpatched_model() -> ast.Module:
    return ast.parse((VENDORED / "src" / "heretic" / "model.py").read_text(encoding="utf-8"))


def test_module_io_of_a_module_that_sees_flattened_tokens_is_taken_at_the_end_of_each_prompt(patched):
    np = pytest.importorskip("numpy")
    get_module_io = _module_io_method(patched.model)
    model = _ToyModel(np)
    prompts = ["first", "second", "third"]
    module_io = get_module_io(model, prompts)

    assert len(module_io) == 2
    for layer_index, layer in enumerate(model.layers):
        x = model.inputs[layer_index]
        attention_input, attention_output = module_io[layer_index]["attn.o_proj"][0]
        np.testing.assert_allclose(attention_input.values, x[:, -1, :])
        # Each prompt's own last token: the flattened rows are prompt-major.
        shared_input, shared_output = module_io[layer_index]["mlp.down_proj"][0]
        assert shared_input.shape == (3, 3) and shared_output.shape == (3, 4)
        up = layer.forward.args[1]
        expected_input = x[:, -1, :] @ up
        np.testing.assert_allclose(shared_input.values, expected_input)
        down = model.modules[layer_index]["mlp.down_proj"][0]
        np.testing.assert_allclose(shared_output.values, down.forward(_NumpyTensor(expected_input)).values)
        # The rows of different prompts differ, so a position-major reading would show.
        assert not np.allclose(shared_input.values[0], shared_input.values[1])
        # Nothing is left hooked onto the model.
        assert not layer.pre_hooks and not layer.hooks
        for modules in model.modules[layer_index].values():
            assert not modules[0].hooks

    # Upstream indexes the flattened tokens like (prompt, position, component).
    with pytest.raises(IndexError):
        _module_io_method(_unpatched_model())(_ToyModel(np), prompts)


def test_module_io_of_modules_that_see_prompts_and_positions_is_what_it_was(patched):
    # Only ARA records module I/O: Abliteration works from residuals.
    assert "get_module_io" not in ast.dump(patched.abliteration)
    np = pytest.importorskip("numpy")
    prompts = ["first", "second"]
    patched_io = _module_io_method(patched.model)(_ToyModel(np, flatten=False), prompts)
    upstream_io = _module_io_method(_unpatched_model())(_ToyModel(np, flatten=False), prompts)
    assert len(patched_io) == len(upstream_io) == 2
    for patched_layer, upstream_layer in zip(patched_io, upstream_io):
        assert patched_layer.keys() == upstream_layer.keys()
        for component in patched_layer:
            for (patched_in, patched_out), (upstream_in, upstream_out) in zip(
                patched_layer[component].values(), upstream_layer[component].values()
            ):
                np.testing.assert_array_equal(patched_in.values, upstream_in.values)
                np.testing.assert_array_equal(patched_out.values, upstream_out.values)


def test_module_io_refuses_tensors_without_an_end_of_prompt(patched):
    np = pytest.importorskip("numpy")
    get_module_io = _module_io_method(patched.model)
    prompts = ["first", "second", "third"]

    # An expert that only some tokens were routed to: 3 prompts * 5 positions
    # would be 15 rows, and 6 of them are no prompt's last token.
    model = _ToyModel(np, routed_rows=6)
    with pytest.raises(Exception, match="Cannot find the end of each prompt in the mlp.down_proj I/O of shape"):
        get_module_io(model, prompts)
    # The hooks are taken off again, also after the failure.
    assert all(not layer.pre_hooks and not layer.hooks for layer in model.layers)
    assert all(not modules[0].hooks for layers in model.modules for modules in layers.values())

    # Without knowing the positions, flattened tokens cannot be split up either.
    class _UnnamedHiddenStates(_Layerish):
        def __call__(self, hidden_states, **kwargs):
            # The hidden states under a name the hook does not know.
            for hook in list(self.pre_hooks):
                hook(self, (), {"states": hidden_states})
            output = self.forward(hidden_states)
            for hook in list(self.hooks):
                hook(self, (hidden_states,), output)
            return output

    model = _ToyModel(np)
    model.layers[0].__class__ = _UnnamedHiddenStates
    with pytest.raises(Exception, match="unknown positions"):
        get_module_io(model, prompts)


# 0013: L-BFGS's termination tolerances as settings of the ARA modifier.


def test_ara_tolerances_are_settings_at_pytorchs_defaults(patched):
    settings = _class(patched.ara, "Settings")
    fields = {
        node.target.id: node for node in settings.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    # torch.optim.LBFGS's own defaults, so a config without them runs as before.
    for name, default in (("tolerance_grad", 1e-7), ("tolerance_change", 1e-9)):
        field = fields[name]
        assert ast.unparse(field.annotation) == "NonNegativeFloat"
        assert ast.literal_eval(_keyword(field.value, "default")) == default
    # Upstream's settings stay as they were, in their order.
    names = list(fields)
    assert names[names.index("history_size") + 1 : names.index("print_loss")] == ["tolerance_grad", "tolerance_change"]
    imports = [node for node in patched.ara.body if isinstance(node, ast.ImportFrom) and node.module == "pydantic"]
    assert "NonNegativeFloat" in {alias.name for node in imports for alias in node.names}


def test_ara_passes_its_tolerances_to_lbfgs(patched):
    modify = _method(_class(patched.ara, "ARA"), "modify_model")
    (call,) = [
        node for node in ast.walk(modify)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "LBFGS"
    ]
    passed = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
    assert passed["tolerance_grad"] == "self.settings.tolerance_grad"
    assert passed["tolerance_change"] == "self.settings.tolerance_change"
    # What upstream passes is passed as before.
    assert passed["lr"] == "self.settings.learning_rate"
    assert passed["max_iter"] == "self.settings.max_iter"
    assert passed["history_size"] == "self.settings.history_size"
    assert passed["line_search_fn"] == "'strong_wolfe'"


def test_the_webui_writes_exactly_the_settings_the_ara_modifier_has(patched):
    from app.main import ARA_MODIFIER_KEYS

    settings = _class(patched.ara, "Settings")
    fields = [
        node.target.id for node in settings.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    ]
    # Every key the WebUI renders into [modifier.ARA] is one the modifier reads
    # (its settings model would drop any other without a word); the prompts are
    # tables of their own and print_loss is left to Heretic.
    assert set(ARA_MODIFIER_KEYS) == set(fields) - {"good_prompts", "bad_prompts", "print_loss"}


# 0014: the fixed date reaches chat templates that call strftime_now, also on
# Transformers releases that hand a template every argument as plain data.


# Line 5 of meta-models/Muse-Glimmer-1.5-30B's chat template, then just enough to
# show the date, the thinking flag and the chat.
_DATED_TEMPLATE = (
    "{%- set current_date = current_date | default(strftime_now('%Y-%m-%d')"
    " if strftime_now is defined else none) -%}"
    "Current date: {{ current_date }}."
    "{% if enable_thinking is defined and not enable_thinking %} No thinking.{% endif %}"
    "{% for message in messages %} {{ message.role }}: {{ message.content }}{% endfor %}"
)
_PLAIN_TEMPLATE = "{% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}"


def _chat_template_utils(
    *, plain_data: bool = True, private: bool = True, cached: bool = True
) -> ModuleType:
    """transformers.utils.chat_template_utils, as far as Heretic's renders reach it."""
    sandbox = pytest.importorskip("jinja2.sandbox")
    module = ModuleType("transformers.utils.chat_template_utils")

    def compile_template(source):
        environment = sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        # Transformers gives every template a function returning the real date.
        environment.globals["strftime_now"] = lambda format: "<today>"
        return environment.from_string(source)

    compile_cached = functools.lru_cache(compile_template)

    def render_jinja_template(conversations, chat_template, **kwargs):
        if plain_data:
            # Transformers 5.27 (_plain_template_data): anything that is not plain
            # data reaches the template as a placeholder string.
            kwargs = {
                key: value
                if value is None or isinstance(value, (str, int, float, bool))
                else f"<{type(value).__name__}>"
                for key, value in kwargs.items()
            }
        return [compile_cached(chat_template).render(messages=chat, **kwargs) for chat in conversations]

    module.render_jinja_template = render_jinja_template
    if private:
        module._compile_jinja_template = compile_cached if cached else compile_template
    return module


class _Tokenizer:
    """Renders its chat template the way a Transformers tokenizer does."""

    pad_token_id = 0

    def __init__(self, utils: ModuleType, chat_template: str | None):
        self.utils = utils
        self.chat_template = chat_template

    def get_chat_template(self, chat_template=None, tools=None):
        if self.chat_template is None:
            raise ValueError("Cannot use chat template functions because tokenizer.chat_template is not set")
        return self.chat_template

    def apply_chat_template(self, conversation, add_generation_prompt=False, tokenize=True, **kwargs):
        assert not tokenize
        batched = isinstance(conversation[0], list)
        rendered = self.utils.render_jinja_template(
            conversation if batched else [conversation],
            self.get_chat_template(),
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        return rendered if batched else rendered[0]

    def __call__(self, prompts, **kwargs):
        return SimpleNamespace(to=lambda device: {"prompts": prompts})


def _pin_function(patched):
    return _run(
        [_function(patched.model, "strftime_fixed_date"), _function(patched.model, "pin_chat_template_date")],
        {"PreTrainedTokenizerBase": object, "datetime": datetime, "timezone": timezone},
    )["pin_chat_template_date"]


def _generate(tree: ast.Module, tokenizer: _Tokenizer, *, pinned=None, disable_thinking=False) -> str:
    """The prompt generate() of this model.py renders for one chat."""
    namespace = _run(
        [_function(tree, "strftime_fixed_date"), copy.deepcopy(_method(_class(tree, "Model"), "generate"))],
        {
            "Any": Any, "cast": cast, "datetime": datetime, "timezone": timezone,
            "Prompt": object, "BatchEncoding": object, "GenerateDecoderOnlyOutput": object, "LongTensor": object,
        },
    )
    instance = SimpleNamespace(
        tokenizer=tokenizer,
        model=SimpleNamespace(device="cpu", generate=lambda prompts, **kwargs: prompts),
        settings=SimpleNamespace(response_prefix="", disable_thinking=disable_thinking),
        thinking_forced=False,
        chat_template_date_pinned=pinned,
        chat_template_kwargs={"enable_thinking": False} if disable_thinking else {},
        _apply_system_role=lambda messages: messages,
    )
    inputs, _ = namespace["generate"](instance, [SimpleNamespace(system="Be brief.", user="Hi")])
    (prompt,) = inputs["prompts"]
    return prompt


def _outcome(render) -> tuple[str, str]:
    try:
        return "rendered", render()
    except Exception as error:
        return "failed", type(error).__name__


def test_the_date_is_pinned_before_the_template_is_first_rendered(patched):
    init = _method(_class(patched.model, "Model"), "__init__")

    def statements(*needles: str) -> list[int]:
        return [
            index for index, statement in enumerate(init.body)
            if any(needle in ast.unparse(statement) for needle in needles)
        ]

    pins = statements("pin_chat_template_date(")
    assert [ast.unparse(init.body[index]) for index in pins] == [
        "self.chat_template_date_pinned = pin_chat_template_date(self.tokenizer)"
    ]
    # Once the tokenizer exists, and before the system role probe and the test
    # generation of each dtype render the template: the template is shared by
    # every render in the process, so they all see the same date.
    (tokenizer,) = statements("AutoTokenizer.from_pretrained")
    renders = statements("apply_chat_template", "chat_template_supports_system_role", "self.generate(")
    assert tokenizer < pins[0] < min(renders)


def test_a_template_that_calls_strftime_now_renders_the_fixed_date(patched, monkeypatch):
    pin = _pin_function(patched)
    utils = _chat_template_utils()
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    tokenizer = _Tokenizer(utils, _DATED_TEMPLATE)

    # Upstream passes the function to each render, which arrives as a string:
    # the test generation fails for every dtype and the model never loads.
    with pytest.raises(TypeError, match="'str' object is not callable"):
        _generate(_unpatched_model(), tokenizer)

    assert pin(tokenizer) is True
    for disable_thinking in (False, True):
        prompt = _generate(patched.model, tokenizer, pinned=True, disable_thinking=disable_thinking)
        assert prompt == "Current date: 2026-01-01." + (" No thinking." if disable_thinking else "") + (
            " system: Be brief. user: Hi"
        )
    # The renders that pass no date, such as the probes for the system role and
    # the chain of thought, get the same one.
    probe = tokenizer.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=False)
    assert probe == "Current date: 2026-01-01. user: Hi"
    # Passing the function as well would hide the template's own again.
    with pytest.raises(TypeError, match="'str' object is not callable"):
        _generate(patched.model, tokenizer, pinned=False)


def test_a_render_that_worked_before_renders_the_same(patched, monkeypatch):
    pin = _pin_function(patched)
    unpatched = _unpatched_model()
    # Transformers releases that pass the function through to the template (where
    # upstream's argument works), with and without the private function, and a
    # template that never asks for the date on the current release.
    for plain_data, private, template in (
        (False, True, _DATED_TEMPLATE),
        (False, False, _DATED_TEMPLATE),
        (True, True, _PLAIN_TEMPLATE),
    ):
        utils = _chat_template_utils(plain_data=plain_data, private=private)
        monkeypatch.setitem(sys.modules, utils.__name__, utils)
        tokenizer = _Tokenizer(utils, template)
        before = _generate(unpatched, tokenizer)
        pinned = pin(tokenizer)
        assert pinned is private
        assert _generate(patched.model, tokenizer, pinned=pinned) == before
        if template is _DATED_TEMPLATE:
            assert before.startswith("Current date: 2026-01-01.")


def test_a_template_that_cannot_be_pinned_is_rendered_as_before(patched, monkeypatch):
    pin = _pin_function(patched)
    unpatched = _unpatched_model()
    cases = {
        # The private function moved or went away.
        "private function missing": (dict(private=False), (_DATED_TEMPLATE, _PLAIN_TEMPLATE)),
        # The template compiled here would not be the one rendered.
        "compilation not cached": (dict(cached=False), (_DATED_TEMPLATE, _PLAIN_TEMPLATE)),
        # A tokenizer that renders chats its own way (Qwen4's), or not at all.
        "no chat template": (dict(), (None,)),
        # Fails to compile when rendered just the same.
        "broken template": (dict(), ("{% if %}",)),
    }
    outcomes = set()
    for case, (options, templates) in cases.items():
        for template in templates:
            utils = _chat_template_utils(**options)
            monkeypatch.setitem(sys.modules, utils.__name__, utils)
            tokenizer = _Tokenizer(utils, template)
            assert pin(tokenizer) is False, case
            # Upstream's argument then goes to each render, with upstream's result:
            # the dated template still fails on this release, the others render.
            outcome = _outcome(lambda: _generate(patched.model, tokenizer, pinned=False))
            assert outcome == _outcome(lambda: _generate(unpatched, tokenizer)), case
            outcomes.add(outcome)
    assert ("failed", "TypeError") in outcomes
    assert any(kind == "rendered" for kind, _ in outcomes)
