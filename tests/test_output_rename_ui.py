"""The rename action of the stored models on the "模型與 Ollama" page (static UI only).

The server side of POST /api/outputs/{name}/rename is tested in test_output_rename.py.
"""

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "app" / "static"


def read(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def language_blocks() -> list[str]:
    blocks = re.split(r"\n  '?(?:zh-TW|zh-CN|en|ja)'?: \{", read("i18n.js"))[1:]
    assert len(blocks) == 4
    return blocks


def function_source(script: str, name: str) -> str:
    """A function's text, up to the next function declared at any indentation."""
    start = script.index(f"function {name}(")
    following = re.compile(r"\n[ \t]*(?:async[ \t]+)?function[ \t]+\w+\(").search(script, start + 1)
    return script[start:following.start()] if following else script[start:]


def test_the_dialog_is_on_the_page_with_its_accessibility_wiring():
    page = read("index.html")
    for element in (
        "outputRenameModal", "outputRenameDialog", "outputRenameTitle", "outputRenameDescription",
        "outputRenameName", "outputRenameInput", "outputRenameProblem", "outputRenameHfNote",
        "outputRenameError", "outputRenameCancel", "outputRenameConfirm",
    ):
        assert f'id="{element}"' in page, element
    dialog = re.search(r'<div class="modal[^"]*" id="outputRenameDialog"[^>]*>', page).group(0)
    for attribute in ('role="dialog"', 'aria-modal="true"', 'aria-labelledby="outputRenameTitle"',
                      'aria-describedby="outputRenameDescription"', 'tabindex="-1"'):
        assert attribute in dialog, attribute
    # The Ollama rename dialog's look, and its label and alert.
    assert "ollama-rename-modal" in dialog
    assert '<label for="outputRenameInput"' in page
    assert re.search(r'id="outputRenameError"[^>]*role="alert"', page)
    # The hint for an <org>--<repo> folder starts hidden; the script decides.
    assert re.search(r'id="outputRenameHfNote"[^>]*\shidden', page)
    # Every element the script looks up exists on the page.
    application = read("app.js")
    for element in set(re.findall(r"\$\('#(outputRename\w+)'\)", application)):
        assert f'id="{element}"' in page, element


def test_each_stored_model_card_has_the_button_between_upload_and_delete():
    application = read("app.js")
    render = function_source(application, "renderOutputs")
    upload = render.index("data-hfu-output=")
    rename = render.index("data-rename-output=")
    delete = render.index("data-delete-output=")
    assert upload < rename < delete
    # Names are escaped wherever they go into the markup.
    assert 'data-rename-output="${escapeHtml(output.name)}"' in render
    assert "escapeHtml(t('outRenameModel', { name: output.name }))" in render
    assert "escapeHtml(t('outRenameButton'))" in render
    # The same kind of button as the Ollama manager's rename.
    assert 'class="secondary model-rename"' in render
    assert "openOutputRename(" in render


def test_the_request_and_the_name_rule_follow_the_contract():
    application = read("app.js")
    assert "`/api/outputs/${encodeURIComponent(from)}/rename`" in application
    assert "JSON.stringify({ new_name: value })" in application
    assert "'Content-Type': 'application/json'" in function_source(application, "confirmOutputRename")
    assert "/^[A-Za-z0-9_-][A-Za-z0-9._-]{0,119}$/" in application
    pattern = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]{0,119}$")
    assert pattern.match("Qwen--Qwen3-4B") and pattern.match("_x") and pattern.match("a" * 120)
    assert not pattern.match(".hidden") and not pattern.match("a" * 121) and not pattern.match("a b")


def test_the_buttons_are_refused_with_the_delete_button():
    application = read("app.js")
    sync = function_source(application, "syncOutputActions")
    assert "'[data-delete-output], [data-rename-output]'" in sync
    assert "hfUpload.outputBusy(name)" in sync
    # Applied after drawing the cards and with every poll of the Ollama import.
    assert "syncOutputActions();" in function_source(application, "renderOutputs")
    assert "syncOutputActions();" in function_source(application, "refreshOllamaImport")
    upload = read("hf-upload.js")
    decorate = function_source(upload, "decorateLibrary")
    assert "[data-rename-output]" in decorate and "'outRenameBlockedUpload'" in decorate


def test_a_rename_refreshes_every_list_that_names_stored_models():
    application = read("app.js")
    confirm = function_source(application, "confirmOutputRename")
    for call in ("hfUpload.outputRenamed(from, to);", "await refreshOutputs();", "renderEvalForm();",
                 "refreshJobs();", "refreshLoras();", "$('#ollamaOutput').value = to;"):
        assert call in confirm, call
    for field in ("#mergeBaseSelect", "#evalModelSource"):
        assert field in confirm, field
    # The job form's seed sources are labelled with the output's name.
    assert "job.output_directory" in function_source(application, "renderSeedSources").split("if (select.dataset.sources")[0]
    upload = read("hf-upload.js")
    assert re.search(r"return \{[^}]*\boutputRenamed\b[^}]*\};", upload)
    renamed = function_source(upload, "outputRenamed")
    for piece in ("hf.ggufTicks", "hf.pendingOpen", "loadSources();", "refreshTask();", "'outRenameHfuReview'"):
        assert piece in renamed, piece


def test_every_string_exists_in_all_four_languages():
    page = read("index.html")
    keys = set()
    for name in ("app.js", "hf-upload.js"):
        keys |= set(re.findall(r"'(outRenam\w+)'", read(name)))
    keys |= set(re.findall(r'data-i18n(?:-placeholder)?="(outRenam\w+)"', page))
    expected = {
        "outRenameButton", "outRenameModel", "outRenameTitle", "outRenameDescription", "outRenameLabel",
        "outRenameNoteMoves", "outRenameNoteKept", "outRenameNoteHf", "outRenameCancel", "outRenameConfirm",
        "outRenaming", "outRenamed", "outRenameEmpty", "outRenameSame", "outRenameTaken", "outRenameChars",
        "outRenameCharsItem", "outRenameDot", "outRenameLong", "outRenameBlockedImport",
        "outRenameBlockedUpload", "outRenameHfuReview",
    }
    assert expected <= keys, expected - keys
    for block in language_blocks():
        missing = [key for key in keys if f" {key}:'" not in block]
        assert not missing, missing


def test_the_static_assets_carry_the_new_version():
    versions = re.findall(r"\?v=([\w-]+)", read("index.html"))
    assert len(versions) == 6 and set(versions) == {"20261220-1"}
