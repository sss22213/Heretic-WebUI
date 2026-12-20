"""The quantization field of the Ollama import form (static UI only).

The server's rules are tested in test_app.py: which types each import path
takes, and that a mismatch stops the import before any conversion or upload.
"""

import re
from pathlib import Path

from app.ollama_import import GGUF_QUANTIZE_TYPES, SAFETENSORS_QUANTIZE_TYPES

STATIC = Path(__file__).resolve().parent.parent / "app" / "static"


def read(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def function_source(script: str, name: str) -> str:
    start = script.index(f"function {name}(")
    following = re.compile(r"\n[ \t]*(?:async[ \t]+)?function[ \t]+\w+\(").search(script, start + 1)
    return script[start:following.start()] if following else script[start:]


def quantize_select() -> str:
    return re.search(r'<select name="quantize" id="ollamaQuantize">.*?</select>', read("index.html")).group(0)


def test_each_import_path_lists_the_types_the_server_takes_on_it():
    select = quantize_select()
    groups = dict(re.findall(r'<optgroup data-path="(\w+)"[^>]*>(.*?)</optgroup>', select))

    assert list(groups) == ["gguf", "safetensors"]
    assert tuple(re.findall(r'value="([^"]+)"', groups["gguf"])) == GGUF_QUANTIZE_TYPES
    assert tuple(re.findall(r'value="([^"]+)"', groups["safetensors"])) == SAFETENSORS_QUANTIZE_TYPES
    # "No quantization" belongs to neither path.
    assert select.index('<option value=""') < select.index("<optgroup")


def test_group_labels_and_help_are_translated_in_every_language():
    page = read("index.html")
    keys = ["quantGroupGguf", "quantGroupSafetensors", "quantHelpGguf", "quantHelpSafetensors", "quantHelpAny"]
    blocks = re.split(r"\n  '?(?:zh-TW|zh-CN|en|ja)'?: \{", read("i18n.js"))[1:]
    assert len(blocks) == 4
    for block in blocks:
        for key in keys:
            assert re.search(rf"\b{key}:'[^']+'", block), key
    for key in keys[:2]:
        assert f'data-i18n-label="{key}"' in page
    assert 'id="ollamaQuantizeHelp" data-i18n="quantHelpAny"' in page
    # An optgroup's text is its label attribute, which data-i18n does not reach.
    assert "element.label = t(element.dataset.i18nLabel)" in function_source(read("app.js"), "applyTranslations")


def test_the_field_follows_the_import_path():
    script = read("app.js")
    update = function_source(script, "updateQuantizeField")
    # Ollama's own types are unavailable once the path is known to be GGUF,
    # and a selection among them moves to the GGUF type of the same width.
    assert "optgroup[data-path=\"safetensors\"] option" in update
    assert "option.disabled = path === 'gguf'" in update
    fallback = dict(re.findall(r"(\w+): '(\w+)'", re.search(r"const GGUF_QUANTIZE_FOR = \{(.*?)\}", script).group(1)))
    assert tuple(fallback) == SAFETENSORS_QUANTIZE_TYPES
    assert set(fallback.values()) <= set(GGUF_QUANTIZE_TYPES)
    # Everything that can change the path refreshes the field.
    assert "updateQuantizeField();" in function_source(script, "updateGgufMode")
    assert "$('#ollamaImportFormat').addEventListener('change', () => { updateQuantizeField(); updateProjectorAvailability();" in script
    output_change = script[script.index("$('#ollamaOutput').addEventListener('change'"):]
    assert "updateQuantizeField();" in output_change[:output_change.index("});")]
    assert "renderOutputs(); updateQuantizeField();" in script


def test_the_projector_toggle_is_off_where_nothing_can_attach_one():
    # A vision model on the Safetensors path used to keep the toggle on by
    # default, and the server then refused the import.
    script = read("app.js")
    availability = function_source(script, "updateProjectorAvailability")
    assert "box.disabled = direct || resolvedImportPath() === 'safetensors';" in availability
    assert "if (box.disabled) box.checked = false;" in availability
    assert "else if (wasDisabled) box.checked = projectorDefault();" in availability
    assert "updateProjectorAvailability();" in function_source(script, "updateProjectorField")
    assert "updateProjectorAvailability();" in function_source(script, "updateGgufMode")
