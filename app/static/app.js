const state = {
  jobs: [], selectedId: null, logOffset: 0, outputs: [], loras: [], poller: null,
  locale: localStorage.getItem('heretic-language') || 'zh-TW', pendingDelete: null, importLoaded: false,
  loraTaskSignature: null, hereticVersion: { master: null, ara: null },
  evalRuns: [], evalPresets: [], evalPresetsOllama: [], evalSignature: null, ollamaModels: [],
  // The last poll of the Ollama import, for the stored models' delete and rename buttons.
  ollamaImport: null,
};
const EVAL_NOTICE_DEFAULT = '評測與 Heretic 任務共用 GPU，同一時間只能執行一項；若評測的 Ollama 位址指向遠端主機，則不佔本機 GPU，可與 Heretic 任務並行。4-bit 量化模型的分數會與 BF16 略有差異，比較時請使用相同設定。';
const EVAL_NOTICE_OLLAMA = 'GGUF 模式透過 Ollama 的 OpenAI 相容 API 評測，只支援生成式任務（如 gsm8k）；hellaswag、mmlu 等選擇題任務需要 logprobs，Ollama API 不提供，請改用 Safetensors 後端。';
const $ = (selector) => document.querySelector(selector);
let lastToastMessage = null;
let lastToastAt = 0;

function t(key, variables = {}) {
  const catalog = window.I18N[state.locale] || window.I18N['zh-TW'];
  let value = catalog[key] || window.I18N['zh-TW'][key] || key;
  Object.entries(variables).forEach(([name, replacement]) => { value = value.replaceAll(`{${name}}`, replacement); });
  return value;
}

function applyTranslations() {
  document.documentElement.lang = { 'zh-TW': 'zh-Hant', 'zh-CN': 'zh-Hans', en: 'en', ja: 'ja' }[state.locale] || 'zh-Hant';
  document.querySelectorAll('[data-i18n]').forEach((element) => {
    if ((element.id === 'console' && state.selectedId) || (element.id === 'ollamaConsole' && state.importLoaded)) return;
    element.textContent = t(element.dataset.i18n);
  });
  document.querySelectorAll('[data-i18n-placeholder]').forEach((element) => { element.placeholder = t(element.dataset.i18nPlaceholder); });
  document.querySelectorAll('[data-i18n-label]').forEach((element) => { element.label = t(element.dataset.i18nLabel); });
  $('#languageSelect').value = state.locale;
}

async function setLanguage(locale, persist = true) {
  if (!window.I18N[locale]) return;
  state.locale = locale;
  localStorage.setItem('heretic-language', locale);
  applyTranslations();
  renderJobs();
  renderOutputs();
  updateOllamaSystem();
  updatePromptFields();
  if (copyTask) showCopyTask(copyTask);
  if (promptPreview && !promptPreview.original) $('#mergePromptOriginal').textContent = t('mpEmpty');
  renderRepoGgufOptions();
  if (state.selectedId) updateSelected();
  renderTrialChart();
  syncSeedTrials();
  ollamaModels.render();
  hfUpload.render();
  renderNetworkMbps();
  renderNetworkLive();
  if (persist) {
    try {
      await api('/api/settings', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ language: locale }) });
      toast(t('languageSaved'));
    } catch (error) { toast(error.message); }
  }
}

function toast(message) {
  const normalized = String(message || '發生未預期的錯誤');
  const now = Date.now();
  if (normalized === lastToastMessage && now - lastToastAt < 30000) return;
  lastToastMessage = normalized; lastToastAt = now;
  const element = $('#toast');
  if (!element) { console.error(normalized); return; }
  element.textContent = normalized; element.classList.add('show');
  window.setTimeout(() => element.classList.remove('show'), 3200);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  const detail = Array.isArray(data?.detail) ? data.detail.map((item) => item.msg).join(', ') : data?.detail;
  if (!response.ok) throw new Error(detail || `HTTP ${response.status}`);
  return data;
}

function escapeHtml(value) {
  const div = document.createElement('div'); div.textContent = value ?? ''; return div.innerHTML.replaceAll('"', '&quot;');
}

function formatTime(value) {
  return value ? new Intl.DateTimeFormat(state.locale, { dateStyle: 'short', timeStyle: 'short' }).format(new Date(value)) : '—';
}

function formatBytes(value) {
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']; let size = Number(value || 0); let unit = 0;
  while (size >= 1024 && unit < units.length - 1) { size /= 1024; unit += 1; }
  return `${size.toFixed(unit ? 1 : 0)} ${units[unit]}`;
}

function statusLabel(status) {
  return t({ queued: 'statusQueued', running: 'statusRunning', completed: 'statusCompleted', failed: 'statusFailed', cancelled: 'statusCancelled' }[status] || status);
}

function showView(name) {
  document.querySelectorAll('.view').forEach((view) => view.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach((item) => item.classList.toggle('active', item.dataset.view === name));
  $(`#${name}View`).classList.add('active');
  if (name === 'jobs') refreshJobs();
  if (name === 'ollama') { refreshCopyTask(); refreshOutputs(); refreshOllamaImport(); ollamaModels.refresh(); }
  if (name === 'lora') { refreshOutputs().then(refreshLoras); refreshLoraTask(); }
  if (name === 'evals') { refreshOutputs().then(refreshEvals); refreshEvalTask(); }
  if (name === 'versions') { refreshHereticVersion(false, 'master'); refreshHereticVersion(false, 'ara'); }
  // Opening the ARA page pre-builds the ara slot so the first job doesn't wait.
  if (name === 'ara') refreshHereticVersion(false, 'ara');
  // A push to ollama.com is followed only while its page is open.
  if (name === 'ollama') ollamaModels.openPage();
  else ollamaModels.leavePage();
  // The live read-out of the transfer limit polls only while its page is open.
  if (name === 'settings') openNetworkSettings();
  else stopNetworkPolling();
  // So is an upload to Hugging Face.
  hfUpload.viewChanged(name);
}

// Which Heretic 2.x modifier an ordinary job edits the model with. Jobs from
// before the choice all ran Abliteration; on the ara channel the field means nothing.
function jobModifier(job) {
  return job.heretic_channel === 'ara' ? null : (job.request.modifier || 'abliteration');
}

function methodLabel(job) {
  return t(jobModifier(job) === 'ara' ? 'methodAra' : 'methodAbliteration');
}

// An ordinary job's method and, for ARA, the settings it ran with.
function methodSummary(job) {
  const request = job.request;
  if (jobModifier(job) !== 'ara') return methodLabel(job);
  const settings = t('araSettingsSummary', {
    rank: request.ara_modifier_lora_rank, steps: request.ara_modifier_n_optimization_steps, iter: request.ara_modifier_max_iter,
    lr: request.ara_modifier_learning_rate, history: request.ara_modifier_history_size,
  });
  // The L-BFGS tolerances unless they are the form's default of 0. A job from
  // before patch 0013 has none and ran with PyTorch's 1e-7 / 1e-9.
  const grad = request.ara_modifier_tolerance_grad ?? 1e-7;
  const change = request.ara_modifier_tolerance_change ?? 1e-9;
  const tolerances = grad !== 0 || change !== 0 ? ` · tolerance ${grad} / ${change}` : '';
  return `${methodLabel(job)} · ${settings}${request.ara_modifier_preserve_row_magnitudes === false ? ` · ${t('araNoPreserve')}` : ''}${tolerances}`;
}

function renderJobs() {
  $('#jobCount').textContent = state.jobs.length;
  const list = $('#jobList');
  if (!state.jobs.length) { list.innerHTML = `<div class="empty-state">${escapeHtml(t('noJobs'))}</div>`; return; }
  list.innerHTML = state.jobs.map((job) => `
    <button class="job-item ${job.id === state.selectedId ? 'active' : ''}" data-id="${escapeHtml(job.id)}">
      <div class="job-item-top"><strong>${escapeHtml(job.request.model)}</strong><span class="status-badge ${job.status}">${escapeHtml(statusLabel(job.status))}</span></div>
      <small>${formatTime(job.created_at)} · ${job.request.n_trials} trials · ${job.heretic_channel === 'ara' ? 'ARA' : escapeHtml(methodLabel(job))}${job.request.reexport_trial_number ? ` · 匯出 t${job.request.reexport_trial_number}` : ''}</small>
    </button>`).join('');
  list.querySelectorAll('.job-item').forEach((item) => item.addEventListener('click', () => selectJob(item.dataset.id)));
}

// Jobs whose study a new master job can start from: they have a study of
// their own (a re-export continues its source's) with master's parameters,
// searched by the method the form has chosen (each searches its own parameters).
function renderSeedSources() {
  const select = $('#seedSource');
  const modifier = $('#jobForm').elements.modifier.value;
  const sources = state.jobs.filter((job) => jobModifier(job) === modifier && !job.request.reexport_source && job.status !== 'queued');
  // The job list is polled; rebuilding an open dropdown would close it. The
  // output's name counts too: a renamed output changes the option's label.
  const signature = `${modifier}:${sources.map((job) => `${job.id}=${job.output_directory}`).join(',')}`;
  if (select.dataset.sources === signature) return;
  const chosen = select.value;
  select.innerHTML = `<option value="" data-i18n="seedNone">${escapeHtml(t('seedNone'))}</option>` + sources.map((job) => {
    const name = job.output_directory.split('/').pop();
    const request = job.request;
    // Jobs of one model differ in little but when they ran and how they searched.
    const searched = modifier === 'ara'
      ? ` · rank ${request.ara_modifier_lora_rank} · ${request.ara_modifier_n_optimization_steps} steps × ${request.ara_modifier_max_iter} iter`
      : (request.thinking_direction ? ' · thinking direction' : '') + (request.whiten_direction ? ' · whitened' : '');
    return `<option value="${escapeHtml(job.id)}">${escapeHtml(`${name} · ${formatTime(job.created_at)} · ${request.n_trials} trials${searched}`)}</option>`;
  }).join('');
  select.dataset.sources = signature;
  select.value = sources.some((job) => job.id === chosen) ? chosen : '';
  // A source that went away frees the typed sets again.
  syncSeedTrials();
}

// ARA's study parameters, the only names an ARA job's seed sets may use.
const ARA_SEED_NAMES = [
  'start_layer_index', 'end_layer_index', 'preserve_good_behavior_weight',
  'steer_bad_behavior_weight', 'overcorrect_relative_weight', 'neighbor_count',
];
const ARA_SEED_EXAMPLE = 'start_layer_index=19, end_layer_index=36, preserve_good_behavior_weight=0.5014, steer_bad_behavior_weight=1.612e-4, overcorrect_relative_weight=0.6292, neighbor_count=9';
const SEED_TRIAL_LIMIT = 8;

// A typed value: a number where it reads as one (1.612e-4 included), else the
// text (Abliteration has choice parameters), without quotes around it.
function seedValue(text) {
  const quoted = text.match(/^"(.*)"$|^'(.*)'$/);
  if (quoted) return quoted[1] ?? quoted[2];
  const number = Number(text);
  return Number.isFinite(number) ? number : text;
}

// The seed sets typed into the form: one per line, as name=value pairs
// separated by commas or as a JSON object. Returns { sets } or { error }.
function parseSeedTrials(text) {
  const sets = [];
  for (const [index, raw] of text.split('\n').entries()) {
    const line = raw.trim();
    const number = index + 1;
    if (!line) continue;
    const parameters = {};
    if (line.startsWith('{')) {
      let parsed;
      try { parsed = JSON.parse(line); } catch (_) { parsed = null; }
      const entries = parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? Object.entries(parsed) : [];
      if (!entries.length || entries.some(([, value]) => typeof value !== 'number' && typeof value !== 'string')) {
        return { error: t('seedTrialsBadJson', { line: number }) };
      }
      entries.forEach(([name, value]) => { parameters[name] = value; });
    } else {
      for (const pair of line.split(',')) {
        const item = pair.trim();
        if (!item) continue;
        const at = item.indexOf('=');
        const name = at < 0 ? '' : item.slice(0, at).trim();
        const value = at < 0 ? '' : item.slice(at + 1).trim();
        if (!name) return { error: t('seedTrialsBadPair', { line: number, item }) };
        if (!value) return { error: t('seedTrialsNoValue', { line: number, name }) };
        if (name in parameters) return { error: t('seedTrialsDuplicate', { line: number, name }) };
        parameters[name] = seedValue(value);
      }
      if (!Object.keys(parameters).length) return { error: t('seedTrialsBadPair', { line: number, item: line }) };
    }
    sets.push(parameters);
  }
  if (sets.length > SEED_TRIAL_LIMIT) return { error: t('seedTrialsTooMany', { count: sets.length, limit: SEED_TRIAL_LIMIT }) };
  return { sets };
}

// One set as a line of the field; JSON where a text would not survive the pairs.
function formatSeedSet(parameters) {
  const entries = Object.entries(parameters);
  const plain = entries.every(([name, value]) => typeof value === 'number' || (!/[,="']/.test(value) && value.trim() === value && !Number.isFinite(Number(value))));
  return plain && entries.every(([name]) => !/[,=]/.test(name)) ? entries.map(([name, value]) => `${name}=${value}`).join(', ') : JSON.stringify(parameters);
}

// Typed seed sets and a seed source are one or the other (the server refuses
// both). The one that holds something disables the other, which keeps what it
// holds; the typed text is checked as it is typed and stops a submit when wrong.
function syncSeedTrials() {
  const form = $('#jobForm');
  const select = form.elements.seed_source;
  const typed = form.elements.seed_trials;
  const ara = form.elements.modifier.value === 'ara';
  const chosen = Boolean(select.value);
  const hasText = typed.value.trim() !== '';
  typed.disabled = chosen;
  select.disabled = !chosen && hasText;
  $('#seedTemplateButton').disabled = chosen;
  $('#seedTrialsNote').hidden = !chosen;
  $('#seedSourceNote').hidden = !select.disabled;
  let problem = '';
  let warning = '';
  if (!chosen && hasText) {
    const parsed = parseSeedTrials(typed.value);
    problem = parsed.error || '';
    // Names of the other method: the server refuses them, so say so now.
    const names = [...new Set((parsed.sets || []).flatMap((parameters) => Object.keys(parameters)))];
    const foreign = names.filter((name) => ARA_SEED_NAMES.includes(name) !== ara);
    if (foreign.length) warning = t(ara ? 'seedTrialsNotAra' : 'seedTrialsAraNames', { names: foreign.join(', ') });
  }
  typed.setCustomValidity(problem);
  const message = $('#seedTrialsMessage');
  message.textContent = problem || warning;
  message.hidden = !message.textContent;
  // ARA's names are known, so its placeholder is a whole example line.
  if (ara) { delete typed.dataset.i18nPlaceholder; typed.placeholder = ARA_SEED_EXAMPLE; }
  else { typed.dataset.i18nPlaceholder = 'seedTrialsPlaceholder'; typed.placeholder = t('seedTrialsPlaceholder'); }
}

async function refreshJobs() {
  try {
    state.jobs = await api('/api/jobs'); renderJobs(); renderSeedSources();
    if (state.selectedId) updateSelected();
  } catch (error) { toast(`任務清單更新失敗：${error?.message || error}`); }
}

function renderOutputs() {
  const select = $('#ollamaOutput');
  const previous = select.value;
  $('#outputCount').textContent = state.outputs.length;
  // An open rename dialog checks its name against this list, in this language.
  updateOutputRename();
  if (!state.outputs.length) {
    select.innerHTML = `<option value="">${escapeHtml(t('noCompleteModels'))}</option>`;
    $('#ollamaOutputHelp').textContent = t('completeOnly');
    $('#outputLibrary').innerHTML = `<div class="empty-state">${escapeHtml(t('noModels'))}</div>`;
    return;
  }
  select.innerHTML = `<option value="">${escapeHtml(t('outputModel'))}</option>` + state.outputs.map((output) =>
    `<option value="${escapeHtml(output.name)}">${escapeHtml(output.name)} · ${formatBytes(output.size)}</option>`
  ).join('');
  if (state.outputs.some((output) => output.name === previous)) select.value = previous;
  $('#ollamaOutputHelp').textContent = t('foundModels', { count: state.outputs.length });
  $('#outputLibrary').innerHTML = state.outputs.map((output) => `
    <article class="model-card">
      <div class="model-icon">◇</div>
      <div class="model-copy"><strong title="${escapeHtml(output.name)}">${escapeHtml(output.name)}</strong><small>${formatBytes(output.size)} · ${output.file_count} ${escapeHtml(t('files'))} · ${escapeHtml(output.architectures?.[0] || 'Unknown')}</small></div>
      <div class="model-actions"><button type="button" class="model-upload" data-hfu-output="${escapeHtml(output.name)}">${escapeHtml(t('hfuCardButton'))}</button><button type="button" class="secondary model-rename" data-edit-output="${escapeHtml(output.name)}" aria-label="${escapeHtml(t('epNamed', { name: output.name }))}">${escapeHtml(t('epTitle'))}</button><button type="button" class="secondary model-rename" data-copy-output="${escapeHtml(output.name)}" aria-label="${escapeHtml(t('mcNamed', { name: output.name }))}">${escapeHtml(t('mcButton'))}</button><button type="button" class="secondary model-rename" data-rename-output="${escapeHtml(output.name)}" title="${escapeHtml(t('outRenameModel', { name: output.name }))}" aria-label="${escapeHtml(t('outRenameModel', { name: output.name }))}">${escapeHtml(t('outRenameButton'))}</button><button class="model-delete" data-delete-output="${escapeHtml(output.name)}" title="${escapeHtml(t('deleteModel'))}" aria-label="${escapeHtml(t('deleteModel'))}">×</button></div>
    </article>`).join('');
  document.querySelectorAll('[data-delete-output]').forEach((button) => button.addEventListener('click', () => openDeleteModal(button.dataset.deleteOutput)));
  document.querySelectorAll('[data-edit-output]').forEach(button => button.addEventListener('click', () => {
    openModelCopy('output', state.outputs.find(item => item.name === button.dataset.editOutput), '', true);
  }));
  document.querySelectorAll('[data-copy-output]').forEach(button => button.addEventListener('click', () => {
    openModelCopy('output', state.outputs.find(item => item.name === button.dataset.copyOutput));
  }));
  document.querySelectorAll('[data-rename-output]').forEach((button) => button.addEventListener('click', () => openOutputRename(button.dataset.renameOutput, button)));
  // The upload buttons (handled by hf-upload.js) and an output being uploaded.
  hfUpload.decorateLibrary();
  syncOutputActions();
}

// The delete and rename buttons of the stored models: the server refuses both
// while that output is being imported into Ollama or uploaded to Hugging Face
// (hf-upload.js's decorateLibrary() blocks them for an upload as well). The
// rename button says why. Called after drawing the cards and with every poll
// of the Ollama import.
function syncOutputActions() {
  const item = state.ollamaImport;
  const importing = item && ['queued', 'running'].includes(item.status) ? item.output_name : null;
  const copying = copyRunning() && copyTask.kind === 'output' ? copyTask.name : null;
  document.querySelectorAll('[data-edit-output]').forEach(button => {
    const name = button.dataset.editOutput;
    button.disabled = name === copying || name === importing || hfUpload.outputBusy(name);
  });
  document.querySelectorAll('[data-copy-output]').forEach(button => {
    const name = button.dataset.copyOutput;
    button.disabled = copyRunning() || name === importing || hfUpload.outputBusy(name);
  });
  document.querySelectorAll('[data-delete-output], [data-rename-output]').forEach((button) => {
    const name = button.dataset.deleteOutput ?? button.dataset.renameOutput;
    const uploading = hfUpload.outputBusy(name);
    button.disabled = name === importing || uploading || name === copying;
    if (button.dataset.renameOutput === undefined) return;
    button.title = t(name === importing ? 'outRenameBlockedImport' : (uploading ? 'outRenameBlockedUpload' : 'outRenameModel'), { name });
  });
}

async function refreshOutputs() {
  try { state.outputs = await api('/api/outputs'); renderOutputs(); updateQuantizeField(); updateProjectorAvailability(); updateMtpField(); updateOllamaSystem(); }
  catch (error) { toast(`模型清單更新失敗：${error?.message || error}`); }
}

function renderLoras() {
  // Adapter-style heretic outputs are listed and deletable like downloaded
  // ones, but stay out of the Ollama import picker: import reads the library.
  const library = state.loras.filter((item) => item.source !== 'outputs');
  $('#loraCount').textContent = state.loras.length;
  $('#loraLibraryCount').textContent = state.loras.length;
  const select = $('#loraSelect');
  const previous = select.value;
  select.innerHTML = library.length
    ? '<option value="">選擇 LoRA</option>' + library.map((item) =>
        `<option value="${escapeHtml(item.name)}">${escapeHtml(item.name)} · ${escapeHtml(item.format)}</option>`
      ).join('')
    : '<option value="">尚無 LoRA</option>';
  if (library.some((item) => item.name === previous)) select.value = previous;
  if (!state.loras.length) {
    $('#loraLibrary').innerHTML = '<div class="empty-state">尚無 LoRA</div>';
  } else {
    $('#loraLibrary').innerHTML = state.loras.map((item) => `
      <article class="model-card">
        <div class="model-icon">⧉</div>
        <div class="model-copy"><strong title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</strong><small>${formatBytes(item.size)} · ${escapeHtml(item.format)} · ${escapeHtml(item.base_model || item.repo_id || 'base model 未知')}</small>${item.source === 'outputs' ? `<small class="merge-hint">${escapeHtml(t('loraFromOutputs'))}</small>` : ''}${item.ollama_adapter_supported === false ? '<small class="merge-hint">此架構需先合併</small>' : ''}</div>
        <div class="model-actions">${item.source === 'outputs' ? `<button type="button" class="model-upload" data-hfu-output="${escapeHtml(item.name)}">${escapeHtml(t('hfuCardButton'))}</button>` : ''}<button class="model-delete" data-delete-lora="${escapeHtml(item.name)}" data-lora-source="${escapeHtml(item.source || 'library')}" title="刪除 LoRA" aria-label="刪除 LoRA">×</button></div>
      </article>`).join('');
    document.querySelectorAll('[data-delete-lora]').forEach((button) =>
      button.addEventListener('click', () => deleteLora(button.dataset.deleteLora, button.dataset.loraSource)));
    hfUpload.decorateLibrary();
  }
  renderMergeForm();
  updateLoraImportHint();
}

// Fetch only when the user opts in. Ignore responses for an earlier base.
let promptPreviewId = 0;
let promptBase = '';
let promptPreview = null;

function updatePromptFields() {
  const enabled = $('#mergePromptEnabled').checked;
  $('#mergePromptFields').hidden = !enabled;
  const mode = $('#mergePromptMode').value;
  const editing = enabled && ['append', 'replace'].includes(mode);
  const text = $('#mergePromptText');
  text.disabled = !editing;
  text.required = editing;
  $('#mergePromptTextField').hidden = !editing;
  $('#mergePromptBackup').disabled = mode === 'keep';
  $('#mergePromptSync').disabled = mode === 'remove' || (mode === 'keep' && !promptPreview?.original);
  const qwen = promptPreview?.files.includes('encoding_qwen4.py') && promptPreview.files.some(path => path.startsWith('tokenizer-compat/'));
  $('#mergePromptHint').textContent = t(mode === 'remove' ? 'mpRemoveHelp' : qwen ? 'mpQwen' : 'mpModeHelp');
  const sync = $('#mergePromptSync').checked && !$('#mergePromptSync').disabled;
  const invalid = editing && !text.value.trim() ? 'mpRequired'
    : editing && sync && text.value.includes('"""') ? 'mpQuotes' : '';
  text.setCustomValidity(invalid ? t(invalid) : '');
}

async function previewMergePrompt(force = false) {
  const base = $('#mergeBaseSelect').value.trim();
  if (!force && base === promptBase) return;
  const id = ++promptPreviewId;
  promptBase = base;
  promptPreview = null;
  updatePromptFields();
  const original = $('#mergePromptOriginal');
  original.classList.remove('error');
  original.textContent = t(base ? 'mpLoading' : 'mpSelect');
  $('#mergePromptSource').textContent = '';
  if (!base || !$('#mergePromptEnabled').checked) return;
  try {
    const result = await api('/api/loras/merge/prompt?base_output=' + encodeURIComponent(base));
    if (id !== promptPreviewId) return;
    promptPreview = result;
    original.textContent = result.original || t('mpEmpty');
    $('#mergePromptSource').textContent = result.files.join(' · ');
    updatePromptFields();
  } catch (error) {
    if (id !== promptPreviewId) return;
    original.classList.add('error');
    original.textContent = error.message;
  }
}

$('#mergePromptEnabled').addEventListener('change', () => previewMergePrompt(true));
$('#mergePromptMode').addEventListener('change', updatePromptFields);
$('#mergePromptText').addEventListener('input', updatePromptFields);
$('#mergePromptSync').addEventListener('change', updatePromptFields);
$('#mergeBaseSelect').addEventListener('change', () => previewMergePrompt());
$('#mergeBaseSelect').addEventListener('input', () => {
  // A partial Hugging Face ID must not initiate a network request.
  ++promptPreviewId;
  promptBase = '';
  promptPreview = null;
  $('#mergePromptOriginal').textContent = t('mpSelect');
  $('#mergePromptSource').textContent = '';
  if (state.outputs.some(output => output.name === $('#mergeBaseSelect').value)) previewMergePrompt();
});

// Keep edits to an auto-filled SYSTEM local to its output, including deletion.
// Other outputs still share the user's common Modelfile, as before.
const systemDrafts = new Map();
let systemOutput = '';
let commonModelfile = '';
function updateOllamaSystem() {
  const field = $('#ollamaModelfile');
  const hint = $('#ollamaSystemHint');
  const output = $('#ollamaSourceMode').value === 'local'
    ? state.outputs.find(item => item.name === $('#ollamaOutput').value) : null;
  const next = output?.system_directive ? output.name : '';
  if (systemOutput !== next) {
    if (systemOutput) systemDrafts.set(systemOutput, field.value);
    else commonModelfile = field.value;
    if (!next) field.value = commonModelfile;
    else if (systemDrafts.has(next)) field.value = systemDrafts.get(next);
    else if (!/^\s*SYSTEM(?:\s|$)/im.test(commonModelfile)) {
      field.value = commonModelfile.trimEnd() + '\n\n' + output.system_directive;
    } else field.value = commonModelfile;
    systemOutput = next;
  }
  hint.hidden = !next;
  if (next) hint.textContent = t(field.value.includes(output.system_directive) ? 'mpFilled' : 'mpManual');
}
$('#ollamaModelfile').addEventListener('input', updateOllamaSystem);

function renderMergeForm() {
  const mergeSelect = $('#mergeLoraSelect');
  const previous = mergeSelect.value;
  const mergeable = state.loras.filter((item) => item.format === 'safetensors');
  mergeSelect.innerHTML = mergeable.length
    ? '<option value="">選擇 LoRA</option>' + mergeable.map((item) =>
        `<option value="${escapeHtml(item.name)}" data-source="${escapeHtml(item.source || 'library')}">${escapeHtml(item.name)}${item.source === 'outputs' ? '（outputs）' : ''}</option>`
      ).join('')
    : '<option value="">尚無 Safetensors LoRA</option>';
  if (mergeable.some((item) => item.name === previous)) mergeSelect.value = previous;
  $('#mergeBaseOptions').innerHTML = state.outputs.map((output) =>
    `<option value="${escapeHtml(output.name)}"></option>`
  ).join('');
  applyMergeSuggestion();
}

function applyMergeSuggestion() {
  const mergeSelect = $('#mergeLoraSelect');
  const selectedSource = mergeSelect.selectedOptions[0]?.dataset.source || 'library';
  const lora = state.loras.find(
    (item) => item.name === mergeSelect.value && (item.source || 'library') === selectedSource
  );
  const help = $('#mergeBaseHelp');
  if (!lora) { help.textContent = '會自動比對 adapter 的 base_model 建議基底；也可輸入 /models 路徑或 Hugging Face model ID（會自動下載至快取）。'; return; }
  const baseInput = $('#mergeBaseSelect');
  if (lora.suggested_base && state.outputs.some((output) => output.name === lora.suggested_base)) {
    if (!baseInput.value) baseInput.value = lora.suggested_base;
    help.textContent = `已依 adapter 設定（${lora.base_model || '未知'}）建議基底：${lora.suggested_base}`;
  } else if (lora.base_model && /^[\w.-]+\/[\w.-]+$/.test(lora.base_model)) {
    if (!baseInput.value) baseInput.value = lora.base_model;
    help.textContent = `找不到符合的本機 output，已填入 adapter 的 HF 基底「${lora.base_model}」；合併時會自動下載至快取（需足夠磁碟空間），也可改選本機 output 或 /models 路徑。`;
  } else {
    help.textContent = lora.base_model
      ? `找不到符合「${lora.base_model}」的本機 output，請從清單選擇、輸入 /models 路徑或 HF model ID。`
      : '此 adapter 未記錄 base model，請確認選擇的基底正確。';
  }
  previewMergePrompt();
  applyMergeAlphaDefault(lora);
  suggestMergeOutputName(lora);
}

// Seeds lora_alpha from the adapter once per selection, so a refresh of the
// LoRA list does not clobber a value the user is editing.
function applyMergeAlphaDefault(lora) {
  const field = $('#mergeLoraAlpha');
  const key = `${lora.source || 'library'}/${lora.name}`;
  if (field.dataset.loraKey !== key) {
    field.dataset.loraKey = key;
    field.value = lora.lora_alpha ?? '';
  }
  updateMergeAlphaHelp(lora);
}

function updateMergeAlphaHelp(lora) {
  const help = $('#mergeLoraAlphaHelp');
  const value = Number($('#mergeLoraAlpha').value);
  if (!lora || lora.r == null || lora.lora_alpha == null) {
    help.textContent = '選擇 LoRA 後會帶入 adapter 的 lora_alpha。實際強度 = lora_alpha ÷ r；調低可減弱 LoRA 的影響。留空沿用 adapter 設定。';
    return;
  }
  const current = value > 0 ? value : lora.lora_alpha;
  const ratio = current / lora.lora_alpha;
  help.textContent = `adapter：r = ${lora.r}、lora_alpha = ${lora.lora_alpha}（強度 ${(lora.lora_alpha / lora.r).toFixed(2)}）。`
    + `目前 ${current} → 強度 ${(current / lora.r).toFixed(2)}，相當於 adapter 效果的 ${Math.round(ratio * 100)}%。`;
}

// Name suggestion follows base + LoRA (+ alpha when overridden); only replaces
// a name the user has not edited.
function suggestMergeOutputName(lora) {
  const baseInput = $('#mergeBaseSelect');
  const output = $('#mergeOutputName');
  if (!baseInput.value || (output.value && output.value !== output.dataset.suggested)) return;
  const baseName = baseInput.value.split('/').filter(Boolean).pop() || 'merged';
  const alpha = Number($('#mergeLoraAlpha').value);
  const suffix = alpha > 0 && alpha !== lora.lora_alpha ? `-a${String(alpha).replace('.', 'p')}` : '';
  output.value = `${baseName}-${lora.name}${suffix}`.replace(/[^a-zA-Z0-9._-]/g, '-').slice(0, 120);
  output.dataset.suggested = output.value;
}

function updateLoraImportHint() {
  const lora = state.loras.find((item) => item.name === $('#loraSelect').value);
  $('#loraBaseHelp').textContent = lora && lora.ollama_adapter_supported === false
    ? '注意：此 adapter 的架構不在 Ollama 支援清單，直接匯入會失敗，建議改用下方「合併為完整模型」。'
    : '請填寫 Ollama 內已有的模型名稱。';
}

async function refreshLoras() {
  try { state.loras = await api('/api/loras'); renderLoras(); }
  catch (error) { toast(`LoRA 清單更新失敗：${error?.message || error}`); }
}

async function deleteLora(name, source = 'library') {
  const outputs = source === 'outputs';
  if (!window.confirm(outputs ? t('confirmDeleteOutputLora').replace('{name}', name) : `確定永久刪除 LoRA「${name}」？`)) return;
  try {
    const query = outputs ? '?source=outputs' : '';
    const result = await api(`/api/loras/${encodeURIComponent(name)}${query}`, { method: 'DELETE' });
    await refreshLoras();
    // The adapter was a job artifact, so the job card now has to show it gone.
    if (outputs) await refreshJobs();
    toast(`已刪除 ${name}，釋放 ${formatBytes(result.deleted_bytes)}。`);
  } catch (error) { toast(error?.message || error); }
}

async function refreshLoraTask() {
  try {
    const task = await api('/api/loras/task');
    if (!task) return;
    $('#loraTaskPanel').hidden = false;
    $('#loraTaskStatus').className = `status-badge ${task.status}`;
    $('#loraTaskStatus').textContent = statusLabel(task.status);
    $('#loraTaskTitle').textContent = task.operation === 'merge'
      ? `${task.base_model} + ${task.lora_name} → ${task.output_name}`
      : `${task.operation === 'download' ? 'Hugging Face' : task.base_model} → ${task.lora_name}${task.model_name ? ` → ${task.model_name}` : ''}`;
    const percent = task.bytes_total ? Math.min(100, Math.round(task.bytes_completed * 100 / task.bytes_total)) : (task.status === 'completed' ? 100 : 0);
    const phases = { queued: '準備中', downloading: '下載中', uploading: '上傳中', creating: '建立模型', merging: '合併中', completed: '完成', failed: '失敗' };
    $('#loraTaskProgress').textContent = task.bytes_total ? `${phases[task.phase] || task.phase} · ${percent}% · ${formatBytes(task.bytes_completed)} / ${formatBytes(task.bytes_total)}` : (phases[task.phase] || task.phase);
    $('#loraTaskProgressBar').style.width = `${percent}%`;
    const consoleElement = $('#loraConsole');
    const nearBottom = consoleElement.scrollHeight - consoleElement.scrollTop - consoleElement.clientHeight < 80;
    consoleElement.textContent = task.log || task.error || phases[task.phase] || task.phase;
    if (nearBottom) consoleElement.scrollTop = consoleElement.scrollHeight;
    const running = ['queued', 'running'].includes(task.status);
    $('#loraDownloadButton').disabled = running;
    $('#loraImportButton').disabled = running;
    $('#loraMergeButton').disabled = running;
    document.querySelectorAll('[data-delete-lora]').forEach((button) => { button.disabled = running && button.dataset.deleteLora === task.lora_name; });
    const signature = `${task.id}:${task.status}`;
    if (state.loraTaskSignature !== signature && task.status === 'completed') {
      if (task.operation === 'merge') await refreshOutputs();
      await refreshLoras();
    }
    state.loraTaskSignature = signature;
  } catch (error) { toast(`LoRA 狀態更新失敗：${error?.message || error}`); }
}

function formatMetric(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return String(value);
  return number >= 0 && number <= 1 ? `${(number * 100).toFixed(2)}%` : number.toFixed(3);
}

function renderEvalForm() {
  const ollama = $('#evalBackend').value === 'ollama';
  $('#evalModelOptions').innerHTML = state.outputs.map((output) =>
    `<option value="${escapeHtml(output.name)}"></option>`
  ).join('');
  const select = $('#evalModelSelect');
  const previous = select.value;
  select.innerHTML = state.ollamaModels.length
    ? '<option value="">選擇 Ollama 模型</option>' + state.ollamaModels.map((name) =>
        `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`
      ).join('')
    : '<option value="">尚無 Ollama 模型（請確認 API 位址）</option>';
  if (state.ollamaModels.includes(previous)) select.value = previous;
  const grid = $('#evalTaskGrid');
  const presets = ollama ? state.evalPresetsOllama : state.evalPresets;
  const checked = grid.dataset.backend === $('#evalBackend').value
    ? new Set(Array.from(grid.querySelectorAll('input:checked')).map((input) => input.value))
    : new Set(ollama ? ['gsm8k'] : ['hellaswag', 'arc_challenge']);
  grid.innerHTML = presets.map((task) => `
    <label class="check-item"><input type="checkbox" value="${escapeHtml(task)}" ${checked.has(task) ? 'checked' : ''}><code>${escapeHtml(task)}</code></label>`
  ).join('');
  if (presets.length) grid.dataset.backend = $('#evalBackend').value;
}

let ollamaModelsRequest = 0;

async function refreshOllamaModels() {
  // Sequence guard: a slow fetch for a previous address must not overwrite
  // the list for the address currently in the field.
  const requestId = ++ollamaModelsRequest;
  const base = $('#evalBaseUrl').value.trim();
  try {
    const data = await api(`/api/ollama/models${base ? `?base_url=${encodeURIComponent(base)}` : ''}`);
    if (requestId !== ollamaModelsRequest) return;
    state.ollamaModels = data.models || [];
    renderEvalForm();
  } catch (error) {
    if (requestId !== ollamaModelsRequest) return;
    state.ollamaModels = [];
    renderEvalForm();
    toast(`Ollama 模型清單取得失敗：${error?.message || error}`);
  }
}

function renderEvalRuns() {
  $('#evalCount').textContent = state.evalRuns.length;
  $('#evalRunCount').textContent = state.evalRuns.length;
  const list = $('#evalRunList');
  if (!state.evalRuns.length) { list.innerHTML = '<div class="empty-state">尚無評測紀錄</div>'; return; }
  list.innerHTML = state.evalRuns.map((run) => {
    const running = ['queued', 'running'].includes(run.status);
    const options = [
      run.num_fewshot === null ? 'few-shot 預設' : `few-shot ${run.num_fewshot}`,
      run.limit ? `每任務 ${run.limit} 題` : '全部題目',
      run.max_gen_toks ? `生成上限 ${run.max_gen_toks} tokens` : null,
      run.num_concurrent ? `並行 ${run.num_concurrent}` : null,
      run.use_cache ? '續跑快取' : null,
      run.backend === 'ollama' ? 'GGUF（Ollama）' : (run.quantization === 'bnb_4bit' ? '4-bit' : 'BF16'),
    ].filter(Boolean).join(' · ');
    const metrics = Object.entries(run.results || {}).map(([task, values]) => `
      <div class="eval-metric-row"><strong>${escapeHtml(task)}</strong>${Object.entries(values).map(([metric, value]) =>
        `<span>${escapeHtml(metric)} ${escapeHtml(formatMetric(value))}</span>`
      ).join('')}</div>`).join('');
    return `
    <article class="eval-run-card">
      <div class="eval-run-head"><span class="status-badge ${escapeHtml(run.status)}">${escapeHtml(statusLabel(run.status))}</span><strong title="${escapeHtml(run.model_source)}">${escapeHtml(run.model_source)}</strong></div>
      ${running ? '<span></span>' : `<button class="model-delete" data-delete-eval="${escapeHtml(run.id)}" title="刪除評測紀錄" aria-label="刪除評測紀錄">×</button>`}
      <div class="eval-run-meta">${formatTime(run.created_at)} · ${escapeHtml(run.tasks.join(', '))} · ${escapeHtml(options)}</div>
      ${metrics ? `<div class="eval-metrics">${metrics}</div>` : ''}
      ${run.error ? `<div class="eval-run-meta">${escapeHtml(run.error)}</div>` : ''}
    </article>`;
  }).join('');
  list.querySelectorAll('[data-delete-eval]').forEach((button) => button.addEventListener('click', () => deleteEvalRun(button.dataset.deleteEval)));
}

async function refreshEvals() {
  try {
    const data = await api('/api/evals');
    state.evalPresets = data.preset_tasks || [];
    state.evalPresetsOllama = data.preset_tasks_ollama || [];
    state.evalRuns = data.runs || [];
    renderEvalForm();
    renderEvalRuns();
  } catch (error) { toast(`評測清單更新失敗：${error?.message || error}`); }
}

async function refreshEvalTask() {
  try {
    const task = await api('/api/evals/task');
    if (!task) return;
    $('#evalTaskPanel').hidden = false;
    $('#evalTaskStatus').className = `status-badge ${task.status}`;
    $('#evalTaskStatus').textContent = statusLabel(task.status);
    $('#evalTaskTitle').textContent = `${task.model_source} · ${task.tasks.join(', ')}`;
    const consoleElement = $('#evalConsole');
    const nearBottom = consoleElement.scrollHeight - consoleElement.scrollTop - consoleElement.clientHeight < 80;
    consoleElement.textContent = task.log || task.error || statusLabel(task.status);
    if (nearBottom) consoleElement.scrollTop = consoleElement.scrollHeight;
    const running = ['queued', 'running'].includes(task.status);
    $('#evalCancelButton').hidden = !running;
    if (!$('#evalSubmitButton').dataset.unavailable) $('#evalSubmitButton').disabled = running;
    const signature = `${task.id}:${task.status}`;
    if (state.evalSignature && state.evalSignature !== signature && !running) await refreshEvals();
    state.evalSignature = signature;
  } catch (error) { toast(`評測狀態更新失敗：${error?.message || error}`); }
}

async function deleteEvalRun(id) {
  if (!window.confirm('確定刪除此評測紀錄？結果 JSON 也會一併刪除。')) return;
  try {
    await api(`/api/evals/${encodeURIComponent(id)}`, { method: 'DELETE' });
    await refreshEvals();
    toast('已刪除評測紀錄。');
  } catch (error) { toast(error?.message || error); }
}

const VERSION_UI_SUFFIX = { master: '', ara: 'Ara' };

function renderHereticVersion(version, channel = 'master') {
  state.hereticVersion[channel] = version;
  const suffix = VERSION_UI_SUFFIX[channel];
  if (!version?.available) {
    $(`#hereticVersionNotice${suffix}`).textContent = version?.error || 'Heretic 版本管理不可用。';
    $(`#updateVersionButton${suffix}`).disabled = true;
    $(`#rollbackVersionButton${suffix}`).disabled = true;
    return;
  }
  $(`#hereticCommit${suffix}`).textContent = version.short_commit;
  $(`#hereticCommit${suffix}`).title = version.commit;
  $(`#hereticSubject${suffix}`).textContent = version.subject;
  $(`#hereticTracking${suffix}`).textContent = `Slot ${version.active_slot} · ${version.remote}/${version.branch}`;
  $(`#hereticCommitTime${suffix}`).textContent = formatTime(version.committed_at);
  $(`#hereticLatest${suffix}`).textContent = version.latest_commit ? version.latest_commit.slice(0, 7) : '尚未檢查';
  $(`#hereticUpdateState${suffix}`).textContent = version.latest_commit ? (version.update_available ? '有新版本可用' : '目前已是最新版') : '按下檢查更新以連線 GitHub';
  const dirty = Boolean(version.dirty);
  const dirtyFiles = $(`#hereticDirtyFiles${suffix}`);
  dirtyFiles.hidden = !dirty;
  dirtyFiles.textContent = dirty ? `未提交修改：\n${version.dirty_files.join('\n')}` : '';
  if (dirty) {
    $(`#hereticVersionNotice${suffix}`).textContent = '偵測到未提交的本機修改。為避免覆蓋，更新與退回功能已鎖定。';
  } else if (version.patch_update_available) {
    $(`#hereticVersionNotice${suffix}`).textContent = 'Managed patch 已變更；按「更新至最新版」以套用新 patch 重建（同一個 commit 也會重建）。更新後請重新建立任務，不要重試舊任務。';
  } else if (version.rebuild_required && version.rebuild_compares_image) {
    // Rebuilding only helps when the image is the older side; after a
    // rollback the slot is, and a rebuild installs the same packages again.
    $(`#hereticVersionNotice${suffix}`).textContent = 'Active slot 宣告的依賴與目前 image 不一致，模型任務可能無法執行：剛更新 slot 時請先同步 upstream-heretic/ 至該 commit 並重新建置 Docker image；若是退回到舊 slot，重建 image 無法解決，請改回與 image 相符的 slot。';
  } else if (version.rebuild_required) {
    $(`#hereticVersionNotice${suffix}`).textContent = '依賴檔案曾變更，請重新建置 Docker image 後再執行模型任務。';
  } else if (version.managed_patches_applied) {
    const patchNames = (version.managed_patches || []).map((item) => item.name).join('、') || 'managed patch';
    $(`#hereticVersionNotice${suffix}`).textContent = `Active Slot ${version.active_slot} 已驗證；managed patch：${patchNames}。`;
  } else if (version.rollback_available) {
    $(`#hereticVersionNotice${suffix}`).textContent = `可退回更新前版本 ${version.previous_short_commit || version.previous_commit?.slice(0, 7)}。`;
  } else {
    $(`#hereticVersionNotice${suffix}`).textContent = 'Working tree 乾淨，可以安全檢查或更新版本。';
  }
  $(`#updateVersionButton${suffix}`).disabled = dirty || !(version.update_available || version.patch_update_available);
  $(`#rollbackVersionButton${suffix}`).disabled = dirty || !version.rollback_available;
}

async function refreshHereticVersion(checkRemote = false, channel = 'master') {
  const checkButton = $(`#checkVersionButton${VERSION_UI_SUFFIX[channel]}`);
  if (checkRemote) { checkButton.disabled = true; checkButton.textContent = '檢查中...'; }
  try {
    const version = await api(`/api/heretic/version?channel=${channel}${checkRemote ? '&check_remote=true' : ''}`);
    renderHereticVersion(version, channel);
  } catch (error) { toast(error.message); }
  finally { if (checkRemote) { checkButton.disabled = false; checkButton.textContent = '檢查更新'; } }
}

async function changeHereticVersion(action, channel = 'master') {
  const isRollback = action === 'rollback';
  const branchLabel = channel === 'ara' ? 'ara' : 'master';
  const prompt = isRollback
    ? `確定退回更新前的 Heretic ${branchLabel} 版本？`
    : `確定將 Heretic 更新至官方 ${branchLabel} 最新版本？`;
  if (!window.confirm(prompt)) return;
  const suffix = VERSION_UI_SUFFIX[channel];
  const button = isRollback ? $(`#rollbackVersionButton${suffix}`) : $(`#updateVersionButton${suffix}`);
  button.disabled = true;
  const original = button.textContent;
  button.textContent = isRollback ? '退回中...' : '更新中...';
  try {
    const result = await api(`/api/heretic/version/${action}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ confirmation: isRollback ? 'ROLLBACK' : 'UPDATE', channel }),
    });
    renderHereticVersion(result, channel);
    let message = result.message;
    if (result.rebuild_required && !isRollback) {
      // When comparing against the image, the repo's vendored snapshot is
      // what the image installs, so rebuilding from it alone changes nothing.
      message += result.rebuild_compares_image
        ? '；此 slot 宣告的依賴與目前 image 不同，請先同步 upstream-heretic/ 並重新建置 image。'
        : '；需要重新建置 image。';
    } else if (result.rebuild_required) {
      // The image still matches the slot that was left, so a rebuild would
      // not give the restored slot its older dependencies.
      message += result.rebuild_compares_image
        ? '；此 slot 宣告的依賴與目前 image 不同，重建 image 也無法解決，任務可能無法執行。'
        : '；此 slot 的依賴檔案與退回前的 slot 不同，請確認目前 image 能執行此版本。';
    }
    toast(message);
  } catch (error) { toast(error.message); await refreshHereticVersion(false, channel); }
  finally { button.textContent = original; }
}

function openDeleteModal(name) {
  state.pendingDelete = name;
  $('#deleteModelName').textContent = name;
  $('#deleteModal').hidden = false;
  $('#deleteCancel').focus();
}

function closeDeleteModal() {
  state.pendingDelete = null;
  $('#deleteModal').hidden = true;
}

async function deletePendingOutput() {
  if (!state.pendingDelete) return;
  const name = state.pendingDelete; const button = $('#deleteConfirm');
  button.disabled = true; button.textContent = t('deleting');
  try {
    const result = await api(`/api/outputs/${encodeURIComponent(name)}`, { method: 'DELETE' });
    closeDeleteModal();
    if ($('#ollamaOutput').value === name) $('#ollamaOutput').value = '';
    await refreshOutputs();
    systemDrafts.delete(name);
    toast(t('modelDeleted', { name, size: formatBytes(result.deleted_bytes) }));
  } catch (error) { toast(error.message); }
  finally { button.disabled = false; button.textContent = t('deletePermanently'); }
}

// Both libraries use a background transfer. A copy never goes through rename.
let copyDialog = null;
let copyTask = null;
let copyPoll = 0;
let copyRequest = 0;

function copyRunning() {
  return ['running', 'cancelling'].includes(copyTask?.status);
}

function copyProblem(value) {
  return copyDialog.kind === 'output'
    ? outputRenameProblem(value, copyDialog.name) : ollamaModels.renameProblem(value, copyDialog);
}

function openModelCopy(kind, model, address = '', editing = false) {
  if (!model || copyDialog) return;
  const local = kind === 'output';
  const inPlace = local && editing;
  if (!inPlace && copyRunning()) { $('#copyTask').scrollIntoView({ block: 'center' }); return; }
  const name = model.name;
  copyDialog = { kind, name, address, sending: false, editing, inPlace, preview: null };
  const input = $('#copyName');
  $('#copyTitle').textContent = t(editing ? 'epTitle' : 'mcTitle');
  $('#copyStart').textContent = t(inPlace ? 'epSave' : editing ? 'epCreate' : 'mcStart');
  $('#copyNameField').hidden = inPlace;
  $('#editPromptFields').hidden = !editing;
  $('#editPromptText').value = '';
  $('#editPromptInfo').textContent = t('epLoading');
  $('#editPromptUndo').hidden = true;
  $('#editPromptSyncField').hidden = !inPlace;
  $('#editPromptSync').checked = inPlace;
  $('#copySource').textContent = name;
  $('#copyStorage').textContent = t(inPlace ? 'epLocal' : local ? 'mcLocal' : 'mcOllama', { size: formatBytes(model.size) });
  $('#copyAddress').hidden = local;
  $('#copyAddress').textContent = address;
  if (!inPlace) {
    const slash = name.lastIndexOf('/') + 1;
    const [stem, tag] = local ? [name] : name.slice(slash).split(':');
    const limit = local ? OUTPUT_NAME_LIMIT : 80;
    for (let i = 1; i < 1000; i++) {
      const suffix = i === 1 ? '-copy' : '-copy-' + i;
      input.value = name.slice(0, slash) + stem.slice(0, limit - suffix.length) + suffix + (tag ? ':' + tag : '');
      if (!['outRenameTaken', 'omRenameTaken'].includes(copyProblem(input.value)?.[0])) break;
    }
  }
  updateCopyForm();
  $('#copyDialog').showModal();
  if (editing) loadPromptEditor(copyDialog, model.digest);
  else { input.focus(); input.select(); }
}

async function loadPromptEditor(dialog, digest) {
  const url = dialog.inPlace ? '/api/outputs/' + encodeURIComponent(dialog.name) + '/system-prompt'
    : '/api/ollama/manager/model/system-prompt?' + new URLSearchParams({ name: dialog.name, base_url: dialog.address, digest });
  try {
    const preview = await api(url);
    if (dialog !== copyDialog) return;
    dialog.preview = preview;
    $('#editPromptText').value = preview.original;
    $('#editPromptSync').checked = Boolean(preview.sync_ollama);
    $('#editPromptUndo').hidden = !preview.previous;
    $('#editPromptInfo').textContent = dialog.inPlace ? preview.files.join(' · ') : t('epOllama');
    updateCopyForm();
    $('#editPromptText').focus();
  } catch (error) {
    if (dialog !== copyDialog) return;
    $('#editPromptInfo').textContent = error.message;
    updateCopyForm();
  }
}

function updateCopyForm(error = '') {
  if (!copyDialog) return;
  const { preview, editing, inPlace, sending } = copyDialog;
  const input = $('#copyName');
  const problem = inPlace ? null : copyProblem(input.value.trim());
  const message = $('#copyProblem');
  const text = $('#editPromptText').value.trim();
  const sync = $('#editPromptSync').checked;
  const unchanged = editing && preview && text === preview.original.trim()
    && (!inPlace || Boolean(text && sync) === preview.has_system);
  const invalid = editing && inPlace && sync && text.includes('"""');
  message.textContent = error || (problem ? t(problem[0], problem[1]) : invalid ? t('mpQuotes') : '');
  message.hidden = !message.textContent;
  input.setAttribute('aria-invalid', String(Boolean(problem)));
  input.disabled = sending || inPlace;
  $('#copyClose').disabled = sending;
  $('#editPromptFields').disabled = sending || !preview;
  $('#editPromptSync').disabled = !text;
  $('#editPromptRemove').hidden = !preview || text !== '' || !(preview.original || preview.has_system);
  $('#copyStart').disabled = sending || Boolean(problem || invalid || unchanged || (editing && !preview));
}

$('#editPromptUndo').addEventListener('click', () => {
  const previous = copyDialog.preview.previous;
  $('#editPromptText').value = previous.text;
  $('#editPromptSync').checked = previous.sync_ollama;
  updateCopyForm();
  $('#editPromptText').focus();
});
$('#editPromptClear').addEventListener('click', () => {
  $('#editPromptText').value = '';
  updateCopyForm();
  $('#editPromptText').focus();
});
$('#editPromptText').addEventListener('input', () => updateCopyForm());
$('#editPromptSync').addEventListener('change', () => updateCopyForm());
$('#copyName').addEventListener('input', () => updateCopyForm());
$('#copyClose').addEventListener('click', () => $('#copyDialog').close());
$('#copyDialog').addEventListener('cancel', event => { if (copyDialog?.sending) event.preventDefault(); });
$('#copyDialog').addEventListener('close', () => {
  copyDialog = null;
  $('#editPromptText').value = '';
});
$('#copyForm').addEventListener('submit', async event => {
  event.preventDefault();
  if (!copyDialog || copyDialog.sending) return;
  updateCopyForm();
  if ($('#copyStart').disabled) return;
  const value = $('#copyName').value.trim();
  const { name, kind, address, preview, inPlace } = copyDialog;
  const local = kind === 'output';
  const path = '/api/outputs/' + encodeURIComponent(name);
  const url = inPlace ? path + '/system-prompt' : local ? path + '/copy' : '/api/ollama/manager/model/copy';
  const prompt = preview && { text: $('#editPromptText').value.trim(), preview_id: preview.preview_id,
    sync_ollama: $('#editPromptSync').checked };
  const body = inPlace ? prompt : local ? { new_name: value } : { name, new_name: value, base_url: address, prompt };
  copyDialog.sending = true;
  updateCopyForm();
  try {
    const job = await api(url, { method: inPlace ? 'PUT' : 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    $('#copyDialog').close();
    if (inPlace) {
      // Refresh the autogenerated directive without discarding a handwritten Modelfile.
      const before = state.outputs.find(output => output.name === name)?.system_directive;
      if (before && systemOutput === name && $('#ollamaModelfile').value.includes(before)) {
        $('#ollamaModelfile').value = $('#ollamaModelfile').value.replace(before, '').trimEnd();
        commonModelfile = $('#ollamaModelfile').value;
        systemOutput = '';
      }
      if (before && systemDrafts.get(name)?.includes(before)) systemDrafts.delete(name);
      await refreshOutputs();
      if (promptBase === name) previewMergePrompt(true);
      toast(t('epSaved'));
      return;
    }
    ++copyRequest;
    showCopyTask(job);
    $('#copyTask').scrollIntoView({ block: 'center' });
  } catch (error) {
    if (!copyDialog) { toast(error.message); return; }
    copyDialog.sending = false;
    updateCopyForm(error.message);
    $(inPlace ? '#editPromptText' : '#copyName').focus();
    if (!inPlace) refreshCopyTask();
  }
});

function showCopyTask(job) {
  clearTimeout(copyPoll);
  const changed = copyTask?.id !== job?.id || copyTask?.status !== job?.status;
  copyTask = job;
  const card = $('#copyTask');
  const active = copyRunning();
  card.hidden = !job || (!active && sessionStorage.getItem('dismissed-copy') === job.id);
  syncOutputActions();
  if (!job || card.hidden) return;
  const percent = job.total ? Math.min(100, Math.floor(100 * job.done / job.total)) : 0;
  $('#copyNames').textContent = job.name + ' → ' + job.new_name;
  const phase = job.status === 'running' ? job.phase : job.status;
  $('#copyPhase').textContent = t('mc_' + phase) + (active && job.total ? ' · ' + percent + '%' : '');
  $('#copyBar').style.width = (job.status === 'completed' ? 100 : percent) + '%';
  $('#copyError').hidden = !job.error;
  $('#copyError').textContent = job.error || '';
  $('#copyStop').hidden = !active || !['checking', 'copying', 'hashing'].includes(job.phase);
  $('#copyStop').disabled = job.status === 'cancelling';
  $('#copyDismiss').hidden = active;
  card.classList.toggle('failed', job.status === 'failed');
  if (active) copyPoll = setTimeout(refreshCopyTask, 1100);
  if (changed && active && job.kind === 'ollama') ollamaModels.refresh();
  if (changed && !active) {
    if (job.kind === 'ollama') ollamaModels.refresh();
    else refreshOutputs().then(() => { renderEvalForm(); refreshLoras(); });
  }
}

async function refreshCopyTask() {
  const id = ++copyRequest;
  try {
    const task = await api('/api/model-copy');
    if (id === copyRequest) showCopyTask(task);
  } catch (error) {
    if (id === copyRequest && copyRunning()) {
      toast(error.message);
      copyPoll = setTimeout(refreshCopyTask, 3000);
    }
  }
}
$('#copyStop').addEventListener('click', async () => {
  if (!copyRunning()) return;
  $('#copyStop').disabled = true;
  try { await api('/api/model-copy/' + copyTask.id + '/cancel', { method: 'POST' }); }
  catch (error) { toast(error.message); }
  refreshCopyTask();
});
$('#copyDismiss').addEventListener('click', () => {
  if (!copyTask || copyRunning()) return;
  sessionStorage.setItem('dismissed-copy', copyTask.id);
  $('#copyTask').hidden = true;
});

// Renaming a stored model (POST /api/outputs/{name}/rename): the server moves
// its folder, the GGUF files converted from it and the WebUI's own records,
// and refuses (409) while anything uses it; the page then reads again every
// list that names stored models.
const OUTPUT_NAME_LIMIT = 120;
// The server's rule: 1 to 120 letters, digits, ".", "_" and "-", not starting with ".".
const OUTPUT_NAME_PATTERN = /^[A-Za-z0-9_-][A-Za-z0-9._-]{0,119}$/;
// The dialog's model (null while closed), the button it was opened from, the
// request under way and the server's answer to the last one.
const outputRename = { name: null, returnFocus: null, busy: false, error: '' };

// What is wrong with a new name, as [key, variables]; null when nothing is.
function outputRenameProblem(value, current) {
  if (!value) return ['outRenameEmpty'];
  if (value === current) return ['outRenameSame'];
  if (!OUTPUT_NAME_PATTERN.test(value)) {
    // Which part of the rule it breaks: the characters, the leading dot or the length.
    const wrong = [...new Set(value.replace(/[A-Za-z0-9._-]/g, ''))];
    if (wrong.length) return ['outRenameChars', { chars: wrong.map((char) => t('outRenameCharsItem', { char })).join(' ') }];
    if (value.startsWith('.')) return ['outRenameDot'];
    return ['outRenameLong', { count: value.length, limit: OUTPUT_NAME_LIMIT }];
  }
  // The server also refuses a folder that is not listed here (409).
  if (state.outputs.some((output) => output.name === value)) return ['outRenameTaken', { name: value }];
  return null;
}

// The card's rename button of a stored model, if it is drawn.
function outputRenameButton(name) {
  return [...document.querySelectorAll('[data-rename-output]')].find((button) => button.dataset.renameOutput === name) || null;
}

function openOutputRename(name, trigger) {
  outputRename.name = name;
  outputRename.returnFocus = trigger;
  outputRename.busy = false;
  outputRename.error = '';
  $('#outputRenameName').textContent = name;
  // A model downloaded from Hugging Face is kept as <org>--<repo>; the import
  // finds it again by that name only.
  $('#outputRenameHfNote').hidden = !name.includes('--');
  const input = $('#outputRenameInput');
  input.value = name;
  updateOutputRename();
  $('#outputRenameModal').hidden = false;
  // Selected, so typing replaces the name and the arrow keys edit it.
  input.focus();
  input.select();
}

// The dialog's changing parts: the check of the typed name, the server's
// answer and the buttons. Called while typing, after each answer and whenever
// the stored models are drawn (a new list or language).
function updateOutputRename() {
  if (!outputRename.name) return;
  const input = $('#outputRenameInput');
  const problem = outputRenameProblem(input.value.trim(), outputRename.name);
  // The untouched current name is a note, not a mistake.
  const invalid = Boolean(problem) && problem[0] !== 'outRenameSame';
  const note = $('#outputRenameProblem');
  note.textContent = problem ? t(problem[0], problem[1]) : '';
  note.hidden = !problem;
  note.className = invalid ? 'field-warning' : 'field-note';
  input.setAttribute('aria-invalid', invalid ? 'true' : 'false');
  const error = $('#outputRenameError');
  error.textContent = outputRename.error;
  error.hidden = !outputRename.error;
  input.disabled = outputRename.busy;
  $('#outputRenameCancel').disabled = outputRename.busy;
  const confirm = $('#outputRenameConfirm');
  confirm.disabled = outputRename.busy || Boolean(problem);
  confirm.textContent = t(outputRename.busy ? 'outRenaming' : 'outRenameConfirm');
}

// restoreFocus: back to the button the dialog was opened from, or the same
// model's once the cards were drawn again.
function closeOutputRename(restoreFocus = true) {
  if (outputRename.busy || !outputRename.name) return;
  const name = outputRename.name;
  const opener = outputRename.returnFocus;
  outputRename.name = null;
  outputRename.returnFocus = null;
  $('#outputRenameModal').hidden = true;
  if (!restoreFocus) return;
  let target = opener && document.body.contains(opener) ? opener : outputRenameButton(name);
  if (!target || target.disabled) target = $('#refreshOutputsButton');
  target.focus();
}

// Tab stays inside the open dialog.
function trapOutputRenameFocus(event) {
  if (event.key !== 'Tab') return;
  const controls = [...$('#outputRenameDialog').querySelectorAll('button:not([disabled]), input:not([disabled])')];
  if (!controls.length) { event.preventDefault(); return; }
  const first = controls[0]; const last = controls[controls.length - 1];
  if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
  else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
}

async function confirmOutputRename() {
  const from = outputRename.name;
  if (!from || outputRename.busy) return;
  const input = $('#outputRenameInput');
  const value = input.value.trim();
  if (outputRenameProblem(value, from)) { input.focus(); return; }
  outputRename.busy = true;
  outputRename.error = '';
  updateOutputRename();
  // Every control is disabled meanwhile; the dialog keeps the keyboard.
  $('#outputRenameDialog').focus();
  let result;
  try {
    result = await api(`/api/outputs/${encodeURIComponent(from)}/rename`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ new_name: value }),
    });
  } catch (error) {
    // The server's sentence (invalid or taken name, model in use or gone, a
    // rename rolled back) stays in the dialog, where the name can be changed.
    outputRename.busy = false;
    outputRename.error = error?.message || String(error);
    updateOutputRename();
    input.focus();
    // The model may be gone, or (without an answer) renamed after all.
    refreshOutputs();
    return;
  }
  outputRename.busy = false;
  const to = result?.new_name || value;
  const chosen = $('#ollamaOutput').value === from;
  closeOutputRename(false);
  toast(t('outRenamed', { from, to }));
  // A name typed or suggested in another form now names nothing.
  [$('#mergeBaseSelect'), $('#evalModelSource')].forEach((field) => { if (field.value.trim() === from) field.value = to; });
  // The upload flow's source list and anything it holds under the old name.
  hfUpload.outputRenamed(from, to);
  await refreshOutputs();
  if (chosen && state.outputs.some((output) => output.name === to)) {
    $('#ollamaOutput').value = to;
    if (systemDrafts.has(from)) { systemDrafts.set(to, systemDrafts.get(from)); systemDrafts.delete(from); }
    updateOllamaSystem();
    updateMtpField();
  }
  // The evaluation's model list; the jobs' and the LoRA page's records and
  // merge-base suggestions come from the server, which rewrote them.
  renderEvalForm();
  refreshJobs();
  refreshLoras();
  // The keyboard goes to the renamed model's button, unless it moved on
  // meanwhile. (Until the browser notices, the hidden dialog keeps the focus.)
  const active = document.activeElement;
  if (!active || active === document.body || !active.isConnected
    || $('#outputLibrary').contains(active) || $('#outputRenameModal').contains(active)) {
    const button = outputRenameButton(to);
    (button && !button.disabled ? button : $('#refreshOutputsButton')).focus();
  }
}

async function refreshOllamaImport() {
  try {
    const item = await api('/api/ollama/import');
    if (!item) return;
    ollamaModels.noteImport(item);
    state.importLoaded = true;
    $('#ollamaImportPanel').hidden = false;
    $('#ollamaStatus').className = `status-badge ${item.status}`;
    $('#ollamaStatus').textContent = statusLabel(item.status);
    $('#ollamaImportTitle').textContent = `${item.output_name} → ${item.model_name}`;
    const percent = item.bytes_total ? Math.min(100, Math.round(item.bytes_completed * 100 / item.bytes_total)) : 0;
    const phase = t({ queued: 'statusQueued', downloading: 'phaseDownloading', converting_bf16: 'phaseConverting', converting_projector: 'phaseProjector', quantizing: 'phaseQuantizing', merging: 'phaseMerging', uploading: 'phaseUploading', creating: 'phaseCreating', completed: 'statusCompleted', failed: 'statusFailed' }[item.phase] || 'phasePreparing');
    $('#ollamaProgress').textContent = item.bytes_total ? `${phase} · ${percent}% · ${formatBytes(item.bytes_completed)} / ${formatBytes(item.bytes_total)}` : phase;
    $('#ollamaProgressBar').style.width = `${percent}%`;
    const consoleElement = $('#ollamaConsole');
    const nearBottom = consoleElement.scrollHeight - consoleElement.scrollTop - consoleElement.clientHeight < 80;
    consoleElement.textContent = item.log || (item.error ? `${statusLabel('failed')}: ${item.error}` : phase);
    if (nearBottom) consoleElement.scrollTop = consoleElement.scrollHeight;
    const running = ['queued', 'running'].includes(item.status);
    $('#ollamaSubmitButton').disabled = running;
    $('#ollamaSubmitButton').textContent = running ? t('importRunning') : t('startImport');
    // The output being imported, or uploaded to Hugging Face, cannot be deleted or renamed.
    state.ollamaImport = item;
    syncOutputActions();
  } catch (error) { toast(`Ollama 狀態更新失敗：${error?.message || error}`); }
}

function selectJob(id) {
  state.selectedId = id; state.logOffset = 0; $('#console').textContent = '';
  renderJobs(); updateSelected(); pollLog(); refreshTrialChart(true);
}

function updateSelected() {
  const job = state.jobs.find((entry) => entry.id === state.selectedId);
  if (!job) return;
  $('#selectedStatus').className = `status-badge ${job.status}`;
  $('#selectedStatus').textContent = statusLabel(job.status);
  $('#selectedTitle').textContent = job.request.model;
  const hereticVersion = job.heretic_slot ? `Heretic${job.heretic_channel === 'ara' ? ' ara' : ''} ${job.heretic_slot}@${(job.heretic_commit || '').slice(0, 7)}` : 'Heretic legacy';
  const method = jobModifier(job) ? ` · ${methodSummary(job)}` : '';
  $('#jobMeta').textContent = `${job.id} · ${hereticVersion}${method} · ${job.output_directory}`;
  $('#cancelButton').hidden = !['queued', 'running'].includes(job.status);
  $('#retryButton').hidden = job.status !== 'failed';
  $('#exportTrialsButton').hidden = !(
    job.status === 'completed' && !job.request.reexport_source
  );
  // A re-export request is a handful of trial fields, not a runnable job setup.
  $('#loadSettingsButton').hidden = Boolean(job.request.reexport_source);
}

async function pollLog() {
  if (!state.selectedId) return;
  try {
    const data = await api(`/api/jobs/${state.selectedId}/log?offset=${state.logOffset}`);
    if (data.content) {
      const consoleElement = $('#console');
      const nearBottom = consoleElement.scrollHeight - consoleElement.scrollTop - consoleElement.clientHeight < 80;
      consoleElement.textContent += data.content;
      if (nearBottom) consoleElement.scrollTop = consoleElement.scrollHeight;
    }
    state.logOffset = data.next_offset; $('#logPosition').textContent = `${state.logOffset.toLocaleString()} bytes`;
  } catch (_) { /* Next poll reconciles state. */ }
}

// A job record carries the exact request it ran with, so a finished job can
// seed the create form instead of being retyped field by field.
const JOB_FORMS = {
  master: { view: 'create', form: '#jobForm', sides: ['good', 'bad', 'goodEval', 'badEval'] },
  ara: { view: 'ara', form: '#araJobForm', sides: ['araGood', 'araBad', 'araGoodEval', 'araBadEval'] },
};
// The settings only one modification method has, by method. The server refuses
// the Abliteration ones on an ARA job, and ARA's mean nothing to Abliteration.
// (Low-VRAM MoE loading works with both; with ARA its note says what that means.)
const MODIFIER_FIELDS = {
  abliteration: [
    'thinking_direction', 'direction_scope', 'max_weight_limit', 'whiten_direction',
    'whitening_shrinkage', 'orthogonalize_direction', 'row_normalization', 'lora_rank',
  ],
  ara: [
    'ara_modifier_preserve_row_magnitudes', 'ara_modifier_lora_rank', 'ara_modifier_n_optimization_steps',
    'ara_modifier_learning_rate', 'ara_modifier_max_iter', 'ara_modifier_history_size',
    'ara_modifier_tolerance_grad', 'ara_modifier_tolerance_change',
  ],
};
// hf_token never leaves the server, and the output name has to stay unique.
const UNLOADABLE_FIELDS = new Set([
  'hf_token', 'heretic_channel', 'output_name',
  'reexport_source', 'reexport_front_index', 'reexport_trial_number',
]);

function loadJobSettings(job) {
  const target = JOB_FORMS[job.heretic_channel === 'ara' ? 'ara' : 'master'];
  const form = $(target.form);
  const modifier = jobModifier(job);
  // An ARA job ran with none of Abliteration's settings and an Abliteration job
  // with none of ARA's, whatever defaults its record holds for them.
  const unused = new Set(modifier ? MODIFIER_FIELDS[modifier === 'ara' ? 'abliteration' : 'ara'] : []);
  if (modifier) {
    // The seed-source list offers the jobs of the chosen method, so the method
    // goes first, or the job's seed source would not be in the list yet.
    form.elements.modifier.value = modifier;
    renderSeedSources();
  }
  // A job older than a setting has no value for it, and what the form holds now
  // is not that job's: put back what the form starts with, or what the job ran
  // with (data-unset) where the form starts with something else. A setting of
  // the method the job did not use gets what the form starts with.
  [...form.elements].forEach((field) => {
    if (!field.name || UNLOADABLE_FIELDS.has(field.name)) return;
    if (field.name in job.request && !unused.has(field.name)) return;
    if (field.type === 'checkbox') field.checked = field.defaultChecked;
    else if (field.tagName === 'SELECT') field.selectedIndex = Math.max(0, [...field.options].findIndex((option) => option.defaultSelected));
    else field.value = unused.has(field.name) ? field.defaultValue : (field.dataset.unset ?? field.defaultValue);
  });
  Object.entries(job.request).forEach(([key, value]) => {
    const field = form.elements[key];
    // Fields the other channel's form doesn't have are simply not its business.
    if (UNLOADABLE_FIELDS.has(key) || unused.has(key) || key === 'seed_trials' || value === undefined || !field) return;
    if (field.type === 'checkbox') field.checked = Boolean(value);
    // null means the job left it unset, so clear whatever is in the form now.
    else field.value = value === null ? '' : value;
  });
  // A job with a seed source also records the sets it took from it; only sets
  // typed by hand go back into the field.
  if (form.elements.seed_trials) {
    const typed = !job.request.seed_source && job.request.seed_trials?.length ? job.request.seed_trials : [];
    form.elements.seed_trials.value = typed.map(formatSeedSet).join('\n');
  }
  showView(target.view);
  // Setting .checked or .value fires no events, so what depends on them needs a
  // nudge; syncModifier also brings low-VRAM MoE's export choice in line.
  syncModifier();
  target.sides.forEach((side) => detectDatasetConfigs(side));
  form.scrollIntoView({ behavior: 'smooth', block: 'start' });
  toast(t('settingsLoaded'));
}

function formPayload(form) {
  const values = Object.fromEntries(new FormData(form));
  ['n_trials', 'n_startup_trials', 'max_response_length', 'batch_size', 'max_batch_size', 'lora_rank'].forEach((key) => { values[key] = Number(values[key]); });
  if (form.elements.offload_outputs_to_cpu) values.offload_outputs_to_cpu = form.elements.offload_outputs_to_cpu.checked;
  values.orthogonalize_direction = form.elements.orthogonalize_direction.checked;
  ['use_ara', 'use_ara_lora', 'use_piqa', 'eval_follows_direction', 'include_cjk_refusal_markers', 'disable_thinking', 'trust_remote_code', 'low_vram_moe', 'thinking_direction', 'whiten_direction']
    .forEach((key) => { if (form.elements[key]) values[key] = form.elements[key].checked; });
  // Only the master form has these; the other one must not send them at all.
  ['max_weight_limit', 'whitening_shrinkage'].forEach((key) => { if (form.elements[key]) values[key] = Number(form.elements[key].value); });
  // Blank is "no limit", which is not the same as a limit of 0.
  ['refusal_limit', 'kl_limit'].forEach((key) => {
    if (!(key in values)) return;
    if (values[key].trim() === '') delete values[key];
    else values[key] = Number(values[key]);
  });
  if (form.elements.ara_lora_rank) values.ara_lora_rank = Number(form.elements.ara_lora_rank.value);
  if (!values.output_name) delete values.output_name;
  if (!values.hf_token) delete values.hf_token;
  if (!values.response_prefix) delete values.response_prefix;
  if (!values.seed_source) delete values.seed_source;
  // Typed seed sets go out as the list the server takes, and only without a
  // seed source (the field is disabled then, and the server refuses both).
  delete values.seed_trials;
  const typedSeeds = form.elements.seed_trials;
  if (typedSeeds && !typedSeeds.disabled && !values.seed_source && typedSeeds.value.trim()) {
    const parsed = parseSeedTrials(typedSeeds.value);
    if (parsed.error) throw new Error(parsed.error);
    values.seed_trials = parsed.sets;
  }
  // Blank means "not set": the server then uses its default (no config, no
  // evaluation dataset of its own, the "text" column).
  ['good_config', 'bad_config', 'good_eval_dataset', 'good_eval_config', 'good_eval_column', 'bad_eval_dataset', 'bad_eval_config', 'bad_eval_column']
    .forEach((key) => { if (!values[key] || !values[key].trim()) delete values[key]; });
  // Only the master form has a method. The server refuses Abliteration's
  // settings on an ARA job (the form's weight limit of 2 among them), so only
  // the chosen method's go out and the server's defaults stand for the rest.
  if (form.elements.modifier) {
    const ara = values.modifier === 'ara';
    if (ara) {
      values.ara_modifier_preserve_row_magnitudes = form.elements.ara_modifier_preserve_row_magnitudes.checked;
      MODIFIER_FIELDS.ara.filter((key) => key !== 'ara_modifier_preserve_row_magnitudes')
        .forEach((key) => { values[key] = Number(form.elements[key].value); });
    }
    MODIFIER_FIELDS[ara ? 'abliteration' : 'ara'].forEach((key) => { delete values[key]; });
  }
  return values;
}

// Auto-detect the configs of an entered HF dataset so multi-config datasets
// (which Heretic can't load by ID) can be picked from a list and resolved.
const DATASET_SIDES = ['good', 'bad', 'goodEval', 'badEval', 'araGood', 'araBad', 'araGoodEval', 'araBadEval'];
const datasetConfigRequest = Object.fromEntries(DATASET_SIDES.map((side) => [side, 0]));
// What the last detection found for each side, and the column it filled in.
const datasetConfigs = {};
const suggestedColumn = {};
// A column the user typed stays; the untouched default and an earlier guess give way.
function suggestDatasetColumn(side, column) {
  const field = $(`#${side}Column`);
  if (!column || (field.value !== 'text' && field.value !== suggestedColumn[side])) return;
  field.value = column;
  suggestedColumn[side] = column;
}
// The configs of one dataset can have different columns, so the chosen one decides.
function suggestColumnOfConfig(side) {
  const chosen = (datasetConfigs[side] || []).find((c) => c.name === $(`#${side}Config`).value.trim());
  if (chosen) suggestDatasetColumn(side, chosen.suggested_column);
  return Boolean(chosen);
}
async function detectDatasetConfigs(side) {
  const repo = $(`#${side}Dataset`).value.trim();
  const datalist = $(`#${side}ConfigOptions`);
  const hint = $(`#${side}DatasetHint`);
  const requestId = ++datasetConfigRequest[side];
  if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) { datasetConfigs[side] = []; datalist.innerHTML = ''; hint.hidden = true; return; }
  try {
    const data = await api(`/api/hf/dataset/configs?repo_id=${encodeURIComponent(repo)}`);
    if (requestId !== datasetConfigRequest[side]) return;
    const configs = data.configs || [];
    datasetConfigs[side] = configs;
    datalist.innerHTML = configs.map((c) => `<option value="${c.name}">`).join('');
    if (configs.length) {
      hint.hidden = false;
      hint.textContent = t('configsDetected', { count: configs.length, list: configs.map((c) => c.name).join('、') });
      if (!suggestColumnOfConfig(side)) suggestDatasetColumn(side, data.suggested_column);
    } else {
      hint.hidden = true;
    }
  } catch (error) {
    if (requestId !== datasetConfigRequest[side]) return;
    datasetConfigs[side] = [];
    datalist.innerHTML = ''; hint.hidden = true;
  }
}
DATASET_SIDES.forEach((side) => {
  $(`#${side}Dataset`).addEventListener('change', () => detectDatasetConfigs(side));
  $(`#${side}Config`).addEventListener('change', () => suggestColumnOfConfig(side));
});

document.querySelectorAll('.nav-item').forEach((button) => button.addEventListener('click', () => showView(button.dataset.view)));
$('#languageSelect').addEventListener('change', (event) => setLanguage(event.target.value));
$('#refreshButton').addEventListener('click', refreshJobs);
$('#refreshOutputsButton').addEventListener('click', refreshOutputs);
$('#refreshLorasButton').addEventListener('click', refreshLoras);
$('#refreshVersionButton').addEventListener('click', () => { refreshHereticVersion(false, 'master'); refreshHereticVersion(false, 'ara'); });
$('#checkVersionButton').addEventListener('click', () => refreshHereticVersion(true, 'master'));
$('#updateVersionButton').addEventListener('click', () => changeHereticVersion('update', 'master'));
$('#rollbackVersionButton').addEventListener('click', () => changeHereticVersion('rollback', 'master'));
$('#checkVersionButtonAra').addEventListener('click', () => refreshHereticVersion(true, 'ara'));
$('#updateVersionButtonAra').addEventListener('click', () => changeHereticVersion('update', 'ara'));
$('#rollbackVersionButtonAra').addEventListener('click', () => changeHereticVersion('rollback', 'ara'));
$('#deleteCancel').addEventListener('click', closeDeleteModal);
$('#deleteConfirm').addEventListener('click', deletePendingOutput);
$('#deleteModal').addEventListener('click', (event) => { if (event.target.id === 'deleteModal') closeDeleteModal(); });
document.addEventListener('keydown', (event) => { if (event.key === 'Escape' && !$('#deleteModal').hidden) closeDeleteModal(); });
$('#outputRenameCancel').addEventListener('click', () => closeOutputRename());
$('#outputRenameConfirm').addEventListener('click', confirmOutputRename);
$('#outputRenameModal').addEventListener('click', (event) => { if (event.target.id === 'outputRenameModal') closeOutputRename(); });
$('#outputRenameModal').addEventListener('keydown', trapOutputRenameFocus);
$('#outputRenameInput').addEventListener('input', () => { outputRename.error = ''; updateOutputRename(); });
$('#outputRenameInput').addEventListener('keydown', (event) => {
  // Not the Enter that ends an input method's composition.
  if (event.key !== 'Enter' || event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  confirmOutputRename();
});
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !event.isComposing && !$('#outputRenameModal').hidden) closeOutputRename();
});
// Which quantization types apply depends on who quantizes: llama.cpp on the
// GGUF path, Ollama itself on the Safetensors path. null: not known yet (a
// repo on "auto" is only resolved after its download). Not asked for a
// ready-made GGUF, which is not quantized again.
function resolvedImportPath() {
  const format = $('#ollamaImportFormat').value;
  if (format !== 'auto') return format;
  if ($('#ollamaSourceMode').value === 'hf') return null;
  return state.outputs.find((entry) => entry.name === $('#ollamaOutput').value)?.recommended_format || null;
}
// The GGUF type of the same width, for a selection the GGUF path cannot use.
const GGUF_QUANTIZE_FOR = { int4: 'q4_K_M', nvfp4: 'q4_K_M', mxfp4: 'q4_K_M', int8: 'q8_0', mxfp8: 'q8_0' };
function updateQuantizeField() {
  const output = $('#ollamaSourceMode').value === 'local'
    ? state.outputs.find(entry => entry.name === $('#ollamaOutput').value) : null;
  const format = $('#ollamaImportFormat');
  const independent = Boolean(output?.independent_copy);
  format.querySelector('option[value="safetensors"]').disabled = independent;
  if (independent && format.value === 'safetensors') format.value = 'auto';
  const note = $('#ollamaFormatHelp');
  note.dataset.i18n = independent ? 'mcImport' : (output ? (output.recommended_format === 'gguf' ? 'autoGgufHelp' : 'autoSafeHelp') : 'gemmaAuto');
  note.textContent = t(note.dataset.i18n);
  const select = $('#ollamaQuantize');
  const help = $('#ollamaQuantizeHelp');
  // A ready-made GGUF: updateGgufMode has disabled the field.
  help.hidden = select.disabled;
  if (select.disabled) return;
  const path = resolvedImportPath();
  // On the Safetensors path the Q types stay selectable: an Ollama before
  // 0.34.1 takes them, and the server checks the version before uploading.
  select.querySelectorAll('optgroup[data-path="safetensors"] option').forEach((option) => { option.disabled = path === 'gguf'; });
  if (path === 'gguf' && GGUF_QUANTIZE_FOR[select.value]) select.value = GGUF_QUANTIZE_FOR[select.value];
  // Retarget data-i18n so a later language switch keeps the right text.
  help.dataset.i18n = { gguf: 'quantHelpGguf', safetensors: 'quantHelpSafetensors' }[path] || 'quantHelpAny';
  help.textContent = t(help.dataset.i18n);
}
// The projector toggle only makes sense for a VL model, and its default follows
// the selection: a vision model imported without it silently loses image input.
function projectorDefault() {
  if ($('#ollamaSourceMode').value === 'hf') return false;
  return Boolean(state.outputs.find((entry) => entry.name === $('#ollamaOutput').value)?.has_vision);
}
function updateProjectorField() {
  const hf = $('#ollamaSourceMode').value === 'hf';
  $('#ollamaProjectorField').hidden = !(hf || projectorDefault());
  $('#ollamaAttachProjector').checked = projectorDefault();
  updateProjectorAvailability();
}
// llama.cpp converts the projector, so only the GGUF conversion can attach
// one: a ready-made GGUF carries no vision weights to convert, and on the
// Safetensors path Ollama reads the whole model itself (the server refuses
// the request there). Back on a path that can, the default applies again.
function updateProjectorAvailability() {
  const box = $('#ollamaAttachProjector');
  const gguf = $('#ollamaGgufSelect');
  const direct = !gguf.disabled && Boolean(gguf.value);
  const wasDisabled = box.disabled;
  box.disabled = direct || resolvedImportPath() === 'safetensors';
  if (box.disabled) box.checked = false;
  else if (wasDisabled) box.checked = projectorDefault();
}
$('#ollamaOutput').addEventListener('change', (event) => {
  updateOllamaSystem();
  const modelName = $('#ollamaModelName');
  if (event.target.value && (!modelName.value || modelName.value === modelName.dataset.suggested)) {
    modelName.value = event.target.value.toLowerCase().replace(/[^a-z0-9._/-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 80);
    modelName.dataset.suggested = modelName.value;
  }
  updateQuantizeField();
  updateProjectorField();
  updateMtpField();
});
$('#ollamaSourceMode').addEventListener('change', (event) => {
  updateOllamaSystem();
  const hf = event.target.value === 'hf';
  $('#ollamaOutput').closest('label').hidden = hf;
  $('#ollamaOutput').disabled = hf;
  $('#ollamaOutput').required = !hf;
  $('#ollamaRepoField').hidden = !hf;
  $('#ollamaRevisionField').hidden = !hf;
  $('#ollamaRepoId').disabled = !hf;
  $('#ollamaRepoId').required = hf;
  $('#ollamaRevision').disabled = !hf;
  $('#ollamaGgufField').hidden = !hf;
  $('#ollamaGgufSelect').disabled = !hf;
  updateProjectorField();
  updateGgufMode();
});
// A repo shipping ready-made GGUF quants can skip the local conversion: the
// chosen file uploads to Ollama as-is, so quantize/import-path do not apply.
// A split set is one entry (named after its first part) that the server
// downloads in full and merges. Projectors and adapters are guessed from the
// file name, so they stay selectable, listed last with a warning; the server
// reads the downloaded file's header and refuses them itself.
let ggufFilesRequest = 0;
let repoGgufFiles = [];
// From /api/system; without llama-gguf-split the server refuses split sets.
let ggufSplitAvailable = true;
// What /api/hf/mtp said about the repo in the form (null while unknown).
let repoMtpStatus = null;
let repoMtpRequest = 0;
function updateGgufMode() {
  const select = $('#ollamaGgufSelect');
  const direct = !select.disabled && Boolean(select.value);
  $('#ollamaQuantize').disabled = direct;
  $('#ollamaImportFormat').disabled = direct;
  updateQuantizeField();
  updateProjectorAvailability();
  // Retarget data-i18n so a later language switch keeps the right label.
  $('#ollamaKeepTitle').dataset.i18n = direct ? 'keepGguf' : 'keepBf16';
  $('#ollamaKeepHelp').dataset.i18n = direct ? 'keepGgufHelp' : 'keepBf16Help';
  $('#ollamaKeepTitle').textContent = t($('#ollamaKeepTitle').dataset.i18n);
  $('#ollamaKeepHelp').textContent = t($('#ollamaKeepHelp').dataset.i18n);
  const kind = direct ? select.selectedOptions[0]?.dataset.kind : '';
  const warning = $('#ollamaGgufWarning');
  warning.hidden = !kind || kind === 'model';
  warning.dataset.i18n = kind === 'projector' ? 'ggufProjectorWarning' : 'ggufAdapterWarning';
  warning.textContent = t(warning.dataset.i18n);
  updateMtpField();
}
// The MTP head toggle. The server decides, per output (/api/outputs) and per
// repo (/api/hf/mtp), whether a head can be brought in and from where; the
// page only adds what the form itself rules out (a ready-made GGUF, the
// Safetensors path) and shows the reason next to the disabled toggle.
function currentMtpStatus() {
  if ($('#ollamaSourceMode').value === 'hf') {
    if ($('#ollamaGgufSelect').value) return { available: false, code: 'gguf_file' };
    if (!/^[\w.-]+\/[\w.-]+$/.test($('#ollamaRepoId').value.trim())) return { available: false, code: 'no_source' };
    return repoMtpStatus || { available: false, code: 'checking' };
  }
  const output = state.outputs.find((entry) => entry.name === $('#ollamaOutput').value);
  if (!output) return { available: false, code: 'no_source' };
  return output.mtp || { available: false, code: 'architecture' };
}
function mtpNoteText(status) {
  if (status.available) {
    if (status.origin === 'source') return status.pending ? t('mtpFromRepo') : t('mtpFromSource', { count: status.tensors });
    return t('mtpFromBase', { base: status.base || '?', count: status.tensors }) + (status.pending ? ` ${t('mtpPending')}` : '');
  }
  const key = {
    architecture: 'mtpReasonArchitecture', no_base: 'mtpReasonNoBase', gguf_file: 'mtpReasonGgufFile',
    format: 'mtpReasonFormat', checking: 'mtpReasonChecking', no_source: 'mtpReasonNoSource', remote: 'mtpReasonRemote',
  }[status.code] || 'mtpReasonBase';
  // The server's own words only where they say what the short reason cannot.
  return ['base', 'remote'].includes(status.code) && status.detail ? `${t(key)} ${status.detail}` : t(key);
}
function updateMtpField() {
  let status = currentMtpStatus();
  const format = $('#ollamaImportFormat');
  if (status.available && !format.disabled && format.value === 'safetensors') status = { available: false, code: 'format' };
  const box = $('#ollamaIncludeMtp');
  box.disabled = !status.available;
  if (box.disabled) box.checked = false;
  const note = $('#ollamaMtpNote');
  note.textContent = mtpNoteText(status);
  note.hidden = !note.textContent;
}
async function detectRepoMtp() {
  const repo = $('#ollamaRepoId').value.trim();
  const requestId = ++repoMtpRequest;
  repoMtpStatus = null;
  updateMtpField();
  if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) return;
  let status;
  try {
    const revision = $('#ollamaRevision').value.trim() || 'main';
    status = await api(`/api/hf/mtp?repo_id=${encodeURIComponent(repo)}&revision=${encodeURIComponent(revision)}`);
  } catch (error) { status = { available: false, code: 'remote', detail: error?.message || String(error) }; }
  if (requestId !== repoMtpRequest) return;
  repoMtpStatus = status;
  updateMtpField();
}
function ggufEntryLabel(file) {
  const kindLabel = { projector: 'ggufKindProjector', adapter: 'ggufKindAdapter' }[file.kind];
  const details = [];
  if (file.missing?.length) details.push(t('ggufIncomplete', { missing: file.missing.slice(0, 5).join(', ') + (file.missing.length > 5 ? ', …' : ''), count: file.part_count }));
  else {
    if (file.part_count > 1) details.push(t('ggufParts', { count: file.part_count }));
    details.push(formatBytes(file.size));
    if (file.part_count > 1 && !ggufSplitAvailable) details.push(t('ggufNeedsRebuild'));
  }
  return `${kindLabel ? `[${t(kindLabel)}] ` : ''}${file.display_name || file.name} · ${details.join(' · ')}`;
}
function renderRepoGgufOptions() {
  const select = $('#ollamaGgufSelect');
  const previous = select.value;
  // DOM properties, never innerHTML: every name here comes from the repo.
  const option = (value, text) => { const element = document.createElement('option'); element.value = value; element.textContent = text; return element; };
  const none = option('', t('ggufNone'));
  none.dataset.i18n = 'ggufNone';
  const models = document.createElement('optgroup'); models.label = t('ggufGroupModels');
  const others = document.createElement('optgroup'); others.label = t('ggufGroupOther');
  repoGgufFiles.forEach((file) => {
    const element = option(file.name, ggufEntryLabel(file));
    element.dataset.kind = file.kind;
    element.disabled = Boolean(file.missing?.length) || (file.part_count > 1 && !ggufSplitAvailable);
    (file.kind === 'model' ? models : others).append(element);
  });
  select.replaceChildren(none, ...[models, others].filter((group) => group.children.length));
  const kept = Array.from(select.options).find((entry) => entry.value === previous && !entry.disabled);
  select.value = kept ? previous : '';
  const modelCount = repoGgufFiles.filter((file) => file.kind === 'model').length;
  let help = repoGgufFiles.length ? t('ggufFound', { models: modelCount, others: repoGgufFiles.length - modelCount }) : t('ggufFileHelp');
  if (!ggufSplitAvailable && repoGgufFiles.some((file) => file.part_count > 1)) help += ` ${t('ggufSplitToolMissing')}`;
  $('#ollamaGgufHelp').textContent = help;
  updateGgufMode();
}
async function detectRepoGgufFiles() {
  const repo = $('#ollamaRepoId').value.trim();
  const requestId = ++ggufFilesRequest;
  repoGgufFiles = [];
  renderRepoGgufOptions();
  if (!/^[\w.-]+\/[\w.-]+$/.test(repo)) return;
  try {
    const revision = $('#ollamaRevision').value.trim() || 'main';
    const data = await api(`/api/hf/gguf/files?repo_id=${encodeURIComponent(repo)}&revision=${encodeURIComponent(revision)}`);
    if (requestId !== ggufFilesRequest) return;
    repoGgufFiles = data.files || [];
    renderRepoGgufOptions();
  } catch (_) { /* Listing is a convenience; the Safetensors path still works. */ }
}
$('#ollamaGgufSelect').addEventListener('change', updateGgufMode);
$('#ollamaImportFormat').addEventListener('change', () => { updateQuantizeField(); updateProjectorAvailability(); updateMtpField(); });
$('#ollamaRevision').addEventListener('change', () => { detectRepoGgufFiles(); detectRepoMtp(); });
$('#ollamaRepoId').addEventListener('change', (event) => {
  const repo = event.target.value.trim();
  if (repo && !$('#ollamaModelName').value) $('#ollamaModelName').value = (repo.split('/').pop() || '').toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 80);
  detectRepoGgufFiles();
  detectRepoMtp();
});
$('#loraSelect').addEventListener('change', (event) => {
  const item = state.loras.find((entry) => entry.name === event.target.value);
  if (item?.base_model) $('#loraBaseModel').value = item.base_model;
  $('#loraBaseHelp').textContent = item?.base_model ? `Adapter metadata 建議：${item.base_model}` : '請填寫 Ollama 內已有、且與訓練相同的基底模型。';
  if (item && !$('#loraModelName').value) $('#loraModelName').value = item.name.toLowerCase().replace(/[^a-z0-9._/-]+/g, '-').slice(0, 80);
});
function bindJobForm({ formId, buttonId, quantNoticeId, tokenHelpId }) {
  const form = $(formId);
  form.elements.quantization.addEventListener('change', (event) => { $(quantNoticeId).hidden = event.target.value !== 'bnb_4bit'; });
  form.addEventListener('submit', async (event) => {
    event.preventDefault(); const button = $(buttonId); button.disabled = true; button.textContent = t('creatingJob');
    try {
      const job = await api('/api/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(formPayload(form)) });
      if (form.elements.hf_token.value) { $(tokenHelpId).textContent = t('tokenSaved'); form.elements.hf_token.placeholder = t('tokenSaved'); }
      form.elements.hf_token.value = ''; state.selectedId = job.id; state.logOffset = 0; showView('jobs'); toast(t('jobCreated'));
    } catch (error) { toast(error.message); }
    finally { button.disabled = false; button.textContent = t('startProcessing'); }
  });
}
bindJobForm({ formId: '#jobForm', buttonId: '#submitButton', quantNoticeId: '#quantNotice', tokenHelpId: '#hfTokenHelp' });
// Heretic refuses to merge a model loaded in low-VRAM MoE mode, so the only
// export that survives the run is the adapter; take the other choice away.
function syncLowVramMoe() {
  const form = $('#jobForm');
  const enabled = form.elements.low_vram_moe.checked;
  const exportSelect = form.elements.export_strategy;
  if (enabled) exportSelect.value = 'adapter';
  exportSelect.querySelector('option[value="merge"]').disabled = enabled;
}
$('#lowVramMoe').addEventListener('change', syncLowVramMoe);
// The method decides which settings apply. The other method's are disabled,
// keeping what they hold for a switch back, and stay out of the job; ARA's own
// show only with ARA, and each Abliteration setting says why it is off.
function syncModifier() {
  const form = $('#jobForm');
  const modifier = form.elements.modifier.value;
  const ara = modifier === 'ara';
  form.querySelectorAll('[data-modifier-only]').forEach((element) => { element.hidden = element.dataset.modifierOnly !== modifier; });
  MODIFIER_FIELDS.ara.forEach((name) => { form.elements[name].disabled = !ara; });
  MODIFIER_FIELDS.abliteration.forEach((name) => { form.elements[name].disabled = ara; });
  form.querySelectorAll('[data-ara-note]').forEach((note) => { note.hidden = !ara; });
  // Retarget data-i18n so a later language switch keeps the right text.
  const help = $('#modifierHelp');
  help.dataset.i18n = ara ? 'modifierHelpAra' : 'modifierHelpAbliteration';
  help.textContent = t(help.dataset.i18n);
  syncLowVramMoe();
  renderSeedSources();
  // The list may not have changed, but the names the typed sets may use did.
  syncSeedTrials();
}
$('#modifierSelect').addEventListener('change', syncModifier);
$('#seedSource').addEventListener('change', syncSeedTrials);
$('#seedTrials').addEventListener('input', syncSeedTrials);
// The template only puts ARA's names on a new line; the values are the user's.
$('#seedTemplateButton').addEventListener('click', () => {
  const typed = $('#seedTrials');
  const template = ARA_SEED_NAMES.map((name) => `${name}=`).join(', ');
  typed.value = typed.value.trim() ? `${typed.value.replace(/\s+$/, '')}\n${template}` : template;
  typed.focus();
  syncSeedTrials();
});
syncModifier();
// A field the browser refuses inside the closed advanced section could not
// show its message, and the job would silently not start.
$('#jobForm').addEventListener('invalid', (event) => {
  const details = event.target.closest('details');
  if (details) details.open = true;
}, true);
bindJobForm({ formId: '#araJobForm', buttonId: '#araSubmitButton', quantNoticeId: '#araQuantNotice', tokenHelpId: '#araHfTokenHelp' });
// The ARA LoRA rank only applies while ARA LoRA mode is active, which itself
// requires ARA to be enabled.
function syncAraToggles() {
  const useAra = $('#araUseAra').checked;
  const useAraLora = $('#araUseAraLora').checked;
  $('#araUseAraLora').disabled = !useAra;
  $('#araLoraRank').disabled = !useAra || !useAraLora;
  // Upstream's ARA-LoRA save path only writes the adapter, so a merge export
  // would fail after the run; switch the form to the workable format.
  const exportSelect = $('#araJobForm').elements.export_strategy;
  if (useAraLora && exportSelect.value === 'merge') exportSelect.value = 'adapter';
}
$('#araUseAra').addEventListener('change', syncAraToggles);
$('#araUseAraLora').addEventListener('change', syncAraToggles);
syncAraToggles();
async function openTrialsModal() {
  const job = state.jobs.find((entry) => entry.id === state.selectedId);
  if (!job) return;
  try {
    const data = await api(`/api/jobs/${job.id}/trials`);
    const front = data.front || [];
    if (!front.length) { toast('日誌中找不到 trial 結果'); return; }
    if (!data.exportable) { toast('此任務的 checkpoint 已不存在，無法重新匯出'); return; }
    // ARA-LoRA 只能從最佳化當下存的 snapshot 忠實還原；重跑 LBFGS 會產生
    // 損壞的 adapter，所以沒有 snapshot 的 trial 直接停用。
    const blocked = (trial) => data.needs_snapshot && !trial.has_snapshot;
    if (data.needs_snapshot && front.every(blocked)) {
      toast('此任務沒有 trial snapshot（patch v4 之前跑的），無法忠實重新匯出；請更新 ara slot 後重新跑最佳化');
      return;
    }
    $('#trialList').innerHTML = front.map((trial) => `
      <label class="trial-option${blocked(trial) ? ' trial-option-disabled' : ''}"><input type="checkbox" value="${trial.front_index}"${blocked(trial) ? ' disabled' : ''}>
        <span>Trial ${trial.trial}</span><code>拒答 ${trial.refusals}/${trial.denominator} · KL ${trial.kl.toFixed(4)}</code>${blocked(trial) ? '<small>（無 snapshot，無法匯出）</small>' : trial.front_index === 0 ? '<small>（原始匯出）</small>' : ''}
      </label>`).join('');
    $('#trialsConfirm').disabled = true;
    $('#trialList').querySelectorAll('input').forEach((box) => box.addEventListener('change', () => {
      $('#trialsConfirm').disabled = !$('#trialList').querySelector('input:checked');
    }));
    $('#trialsModal').hidden = false;
  } catch (error) { toast(error.message); }
}
$('#exportTrialsButton').addEventListener('click', openTrialsModal);
initTrialChart();
ollamaModels.init();
hfUpload.init();
$('#loadSettingsButton').addEventListener('click', () => {
  const job = state.jobs.find((entry) => entry.id === state.selectedId);
  if (job) loadJobSettings(job);
});
$('#trialsCancel').addEventListener('click', () => { $('#trialsModal').hidden = true; });
$('#trialsModal').addEventListener('click', (event) => { if (event.target.id === 'trialsModal') $('#trialsModal').hidden = true; });
document.addEventListener('keydown', (event) => { if (event.key === 'Escape' && !$('#trialsModal').hidden) $('#trialsModal').hidden = true; });
$('#trialsConfirm').addEventListener('click', async () => {
  const selected = Array.from($('#trialList').querySelectorAll('input:checked')).map((box) => Number(box.value));
  if (!selected.length) return;
  const button = $('#trialsConfirm'); button.disabled = true;
  try {
    const result = await api(`/api/jobs/${state.selectedId}/reexport`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ front_indices: selected }),
    });
    $('#trialsModal').hidden = true;
    toast(`已排入 ${result.jobs.length} 個匯出任務，將依序執行`);
    await refreshJobs();
  } catch (error) { toast(error.message); button.disabled = false; }
});
$('#cancelButton').addEventListener('click', async () => {
  if (!state.selectedId || !window.confirm(t('confirmCancel'))) return;
  try { await api(`/api/jobs/${state.selectedId}/cancel`, { method: 'POST' }); await refreshJobs(); toast(t('cancelSent')); }
  catch (error) { toast(error.message); }
});
$('#retryButton').addEventListener('click', async () => {
  if (!state.selectedId || !window.confirm(t('confirmRetry'))) return;
  try { await api(`/api/jobs/${state.selectedId}/retry`, { method: 'POST' }); await refreshJobs(); toast(t('retrySent')); }
  catch (error) { toast(error.message); }
});
$('#ollamaForm').addEventListener('submit', async (event) => {
  event.preventDefault(); const button = $('#ollamaSubmitButton'); button.disabled = true; button.textContent = t('creatingImport');
  const values = Object.fromEntries(new FormData(event.target));
  if (!values.quantize) values.quantize = null;
  values.keep_intermediate = event.target.elements.keep_intermediate.checked;
  const projector = event.target.elements.attach_projector;
  values.attach_projector = !projector.disabled && !$('#ollamaProjectorField').hidden && projector.checked;
  values.include_mtp = !$('#ollamaIncludeMtp').disabled && $('#ollamaIncludeMtp').checked;
  const hfMode = $('#ollamaSourceMode').value === 'hf';
  // The visible editor is authoritative, even after removing the saved SYSTEM.
  if (!hfMode) values.use_saved_system = false;
  if (hfMode && !values.revision) values.revision = 'main';
  if (!values.gguf_file) delete values.gguf_file;
  try {
    await api(hfMode ? '/api/ollama/import/hf' : '/api/ollama/import', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(values) });
    $('#ollamaImportPanel').hidden = false; await refreshOllamaImport(); toast(t('importStarted'));
  } catch (error) { toast(error.message); button.disabled = false; button.textContent = t('startImport'); }
});

$('#loraDownloadForm').addEventListener('submit', async (event) => {
  event.preventDefault(); const button = $('#loraDownloadButton'); button.disabled = true;
  const values = Object.fromEntries(new FormData(event.target));
  if (!values.filename) delete values.filename;
  if (!values.hf_token) delete values.hf_token;
  try {
    await api('/api/loras/download', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(values) });
    event.target.elements.hf_token.value = ''; $('#loraTaskPanel').hidden = false; await refreshLoraTask(); toast('LoRA 下載已開始');
  } catch (error) { toast(error.message); button.disabled = false; }
});

$('#loraImportForm').addEventListener('submit', async (event) => {
  event.preventDefault(); const button = $('#loraImportButton'); button.disabled = true;
  const values = Object.fromEntries(new FormData(event.target));
  try {
    await api('/api/loras/import', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(values) });
    $('#loraTaskPanel').hidden = false; await refreshLoraTask(); toast('LoRA 正在匯入 Ollama');
  } catch (error) { toast(error.message); button.disabled = false; }
});

$('#loraMergeForm').addEventListener('submit', async (event) => {
  event.preventDefault(); const button = $('#loraMergeButton'); button.disabled = true;
  const values = Object.fromEntries(new FormData(event.target));
  values.lora_source = $('#mergeLoraSelect').selectedOptions[0]?.dataset.source || 'library';
  if (values.lora_alpha === '' || values.lora_alpha === undefined) delete values.lora_alpha;
  else values.lora_alpha = Number(values.lora_alpha);
  if ($('#mergePromptEnabled').checked) {
    if (!promptPreview || promptBase !== values.base_output.trim()) {
      button.disabled = false;
      toast(t('mpWait'));
      await previewMergePrompt(true);
      return;
    }
    const text = $('#mergePromptText');
    values.prompt = {
      mode: $('#mergePromptMode').value, text: text.disabled ? '' : text.value,
      preview_id: promptPreview.preview_id,
      backup: $('#mergePromptBackup').checked,
      sync_ollama: !$('#mergePromptSync').disabled && $('#mergePromptSync').checked,
    };
  }
  try {
    await api('/api/loras/merge', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(values) });
    $('#loraTaskPanel').hidden = false; await refreshLoraTask(); toast('LoRA 合併已開始');
  } catch (error) { toast(error.message); button.disabled = false; }
});

$('#mergeLoraSelect').addEventListener('change', () => { $('#mergeOutputName').value = ''; applyMergeSuggestion(); });
$('#mergeLoraAlpha').addEventListener('input', () => {
  const mergeSelect = $('#mergeLoraSelect');
  const selectedSource = mergeSelect.selectedOptions[0]?.dataset.source || 'library';
  const lora = state.loras.find((item) => item.name === mergeSelect.value && (item.source || 'library') === selectedSource);
  if (!lora) return;
  updateMergeAlphaHelp(lora);
  suggestMergeOutputName(lora);
});
$('#mergeBaseSelect').addEventListener('change', applyMergeSuggestion);
$('#mergeBaseSelect').addEventListener('input', (event) => {
  if (event.target.value.includes(':')) {
    $('#mergeBaseHelp').textContent = 'Ollama 模型（GGUF）無法作為合併基底；請輸入 outputs 名稱、/models 路徑或 HF model ID（例：Qwen/Qwen3.6-27B）。';
  }
});
$('#loraSelect').addEventListener('change', updateLoraImportHint);

$('#refreshEvalsButton').addEventListener('click', () => {
  refreshOutputs().then(refreshEvals);
  if ($('#evalBackend').value === 'ollama') refreshOllamaModels();
});
$('#evalBackend').addEventListener('change', () => {
  const ollama = $('#evalBackend').value === 'ollama';
  $('#evalBaseUrlField').hidden = !ollama;
  $('#evalBaseUrl').required = ollama;
  $('#evalQuantField').hidden = ollama;
  $('#evalConcurrencyField').hidden = !ollama;
  $('#evalRetriesField').hidden = !ollama;
  $('#evalModelSource').hidden = ollama;
  $('#evalModelSource').required = !ollama;
  $('#evalModelSelect').hidden = !ollama;
  $('#evalModelSelect').required = ollama;
  $('#evalModelHelp').textContent = ollama
    ? '選擇 Ollama 內已有的模型；分數反映該量化版本的實際表現。'
    : '支援 outputs 內的完整模型、/models 內的本機模型，或 Hugging Face model ID（會下載至快取）。';
  if (!$('#evalSubmitButton').dataset.unavailable) {
    $('#evalNotice').textContent = ollama ? EVAL_NOTICE_OLLAMA : EVAL_NOTICE_DEFAULT;
  }
  $('#evalModelSource').value = '';
  const maxGen = $('#evalMaxGenToks');
  if (ollama && !maxGen.value) maxGen.value = '2048';
  if (ollama) refreshOllamaModels();
  renderEvalForm();
});
$('#evalBaseUrl').addEventListener('change', () => { if ($('#evalBackend').value === 'ollama') refreshOllamaModels(); });
let evalBaseUrlDebounce = 0;
$('#evalBaseUrl').addEventListener('input', () => {
  window.clearTimeout(evalBaseUrlDebounce);
  evalBaseUrlDebounce = window.setTimeout(() => {
    if ($('#evalBackend').value === 'ollama') refreshOllamaModels();
  }, 600);
});
// Enter inside the form would submit and start an eval; confirm the URL instead.
$('#evalBaseUrl').addEventListener('keydown', (event) => {
  if (event.key !== 'Enter') return;
  event.preventDefault();
  if ($('#evalBackend').value === 'ollama') refreshOllamaModels();
});
$('#evalForm').addEventListener('submit', async (event) => {
  event.preventDefault(); const button = $('#evalSubmitButton'); button.disabled = true;
  const form = event.target;
  const selected = Array.from($('#evalTaskGrid').querySelectorAll('input:checked')).map((input) => input.value);
  const custom = form.elements.custom_tasks.value.trim();
  const tasks = selected.concat(custom ? [custom] : []).join(',');
  const backend = form.elements.backend.value;
  const payload = {
    model_source: backend === 'ollama' ? $('#evalModelSelect').value : form.elements.model_source.value.trim(),
    tasks,
    batch_size: Number(form.elements.batch_size.value || 0),
    quantization: form.elements.quantization.value,
    backend,
    log_samples: form.elements.log_samples.checked,
    use_cache: form.elements.use_cache.checked,
  };
  if (form.elements.max_gen_toks.value !== '') payload.max_gen_toks = Number(form.elements.max_gen_toks.value);
  if (backend === 'ollama') {
    payload.base_url = form.elements.base_url.value.trim();
    payload.quantization = 'none';
    if (form.elements.num_concurrent.value !== '') payload.num_concurrent = Number(form.elements.num_concurrent.value);
    if (form.elements.max_retries.value !== '') payload.max_retries = Number(form.elements.max_retries.value);
  }
  if (form.elements.num_fewshot.value !== '') payload.num_fewshot = Number(form.elements.num_fewshot.value);
  if (form.elements.limit.value !== '') payload.limit = Number(form.elements.limit.value);
  try {
    await api('/api/evals', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    $('#evalTaskPanel').hidden = false; await refreshEvalTask(); await refreshEvals(); toast('評測已開始');
  } catch (error) { toast(error.message); button.disabled = false; }
});
$('#evalCancelButton').addEventListener('click', async () => {
  if (!window.confirm('確定取消目前的評測？')) return;
  try { await api('/api/evals/cancel', { method: 'POST' }); await refreshEvalTask(); await refreshEvals(); toast('已取消評測'); }
  catch (error) { toast(error?.message || error); }
});

// The transfer speed limit on the settings page (GET/PUT /api/settings/network).
// The form holds what is stored: it is filled when the page opens and when a
// save answers, never by the polls, so they cannot overwrite what is being
// typed. The polls (2 seconds after each answer, only while the page is open
// and the tab visible) bring the live read-out and whether the limit can work.
const NETWORK_POLL_MS = 2000;
const network = { status: null, error: null, fill: true, loaded: false, saving: false, request: 0, timer: 0 };
const networkPageOpen = () => $('#settingsView').classList.contains('active');
const networkLimitFields = () => [[$('#netDownloadLimit'), $('#netDownloadMbps')], [$('#netUploadLimit'), $('#netUploadMbps')]];

function formatNetworkNumber(value, fixed = false) {
  return new Intl.NumberFormat(state.locale, { minimumFractionDigits: fixed ? 2 : 0, maximumFractionDigits: 2 }).format(value);
}

// What a typed cap is in Mbps (1 MB = 1,000,000 bytes), or why it is not one;
// the bounds are the input's own, which the browser also enforces on save.
function networkMbpsText(input) {
  if (!input.validity.valid) return t('netOutOfRange', { min: formatNetworkNumber(Number(input.min)), max: formatNetworkNumber(Number(input.max)) });
  if (input.value.trim() === '') return t('netNoCap');
  return t('netMbps', { mbps: formatNetworkNumber(Number(input.value) * 8) });
}

function renderNetworkMbps() {
  networkLimitFields().forEach(([input, note]) => { note.textContent = networkMbpsText(input); });
}

function fillNetworkForm(status) {
  const form = $('#networkForm');
  form.elements.enabled.checked = Boolean(status.enabled);
  form.elements.download_limit_mb_s.value = status.download_limit_mb_s ?? '';
  form.elements.upload_limit_mb_s.value = status.upload_limit_mb_s ?? '';
  renderNetworkMbps();
}

// Where the limit cannot work it cannot be switched on; a limit stored on
// before that can still be switched off, and then stays off.
function syncNetworkSwitch() {
  const box = $('#netEnabled');
  box.disabled = network.status?.available === false && !box.checked;
}

// Saving before the stored values have come in would overwrite them with blanks.
function syncNetworkSaveButton() {
  $('#netSaveButton').disabled = !network.loaded || network.saving;
}

function renderNetworkLive() {
  const status = network.status;
  syncNetworkSwitch();
  const unavailable = $('#netUnavailable');
  unavailable.hidden = status?.available !== false;
  // The server's reason is a zh-TW sentence; the lead-in is in the page's language.
  unavailable.textContent = unavailable.hidden ? '' : [t('netUnavailable'), status.unavailable_reason].filter(Boolean).join(' ');
  const error = $('#netLiveError');
  error.hidden = !network.error;
  error.textContent = network.error ? t('netLiveError', { error: network.error }) : '';
  // After a failed poll the last numbers would pass for current ones.
  const live = network.error ? null : status;
  const badge = $('#netActiveBadge');
  badge.className = `status-badge ${live?.active ? 'running' : 'idle'}`;
  badge.textContent = live ? t(live.active ? 'netActive' : (live.enabled ? 'netNotRunning' : 'netOff')) : '—';
  [['#netDownloadRate', '#netDownloadRateMbps', 'download_rate_mb_s'], ['#netUploadRate', '#netUploadRateMbps', 'upload_rate_mb_s']].forEach(([rate, mbps, key]) => {
    const value = Number(live?.[key]);
    const known = Boolean(live) && Number.isFinite(value);
    $(rate).textContent = known ? `${formatNetworkNumber(value, true)} MB/s` : '—';
    $(mbps).textContent = known ? `${formatNetworkNumber(value * 8)} Mbps` : '';
  });
  const connections = Number(live?.connections);
  $('#netConnections').textContent = live && Number.isFinite(connections) ? formatNetworkNumber(connections) : '—';
  // While the limiter runs, a command started in the container can be pointed
  // at it by hand. Unchanged text is not rewritten, so a poll keeps a selection.
  const proxy = live?.proxy_url || '';
  $('#netProxy').hidden = !proxy;
  const example = proxy ? `docker exec -e HTTPS_PROXY=${proxy} <container> hf upload …` : '';
  if ($('#netProxyUrl').textContent !== proxy) $('#netProxyUrl').textContent = proxy;
  if ($('#netProxyExample').textContent !== example) $('#netProxyExample').textContent = example;
}

// The clipboard API needs a secure page; over plain http from another machine
// the command is selected instead, for the user to copy.
async function copyNetworkProxyExample() {
  const example = $('#netProxyExample');
  try {
    await navigator.clipboard.writeText(example.textContent);
    toast(t('netCopied'));
  } catch (_) {
    window.getSelection().selectAllChildren(example);
    toast(t('netCopyFailed'));
  }
}

// One GET. `announce` toasts a failure: on opening the page, not on every poll.
async function refreshNetworkSettings(announce = false) {
  const requestId = ++network.request;
  try {
    const status = await api('/api/settings/network');
    if (requestId !== network.request) return;
    network.status = status;
    network.error = null;
    if (network.fill) { fillNetworkForm(status); network.fill = false; network.loaded = true; }
  } catch (error) {
    if (requestId !== network.request) return;
    network.error = error?.message || String(error);
    if (announce) toast(t('netLoadError', { error: network.error }));
  }
  syncNetworkSaveButton();
  renderNetworkLive();
}

function stopNetworkPolling() {
  window.clearTimeout(network.timer);
  network.timer = 0;
}

function scheduleNetworkPoll() {
  stopNetworkPolling();
  if (document.hidden || !networkPageOpen()) return;
  network.timer = window.setTimeout(async () => {
    network.timer = 0;
    await refreshNetworkSettings();
    scheduleNetworkPoll();
  }, NETWORK_POLL_MS);
}

async function openNetworkSettings() {
  stopNetworkPolling();
  // Opening the page shows what is stored, not what was typed and left unsaved.
  network.fill = true;
  await refreshNetworkSettings(true);
  scheduleNetworkPoll();
}

document.addEventListener('visibilitychange', () => {
  if (document.hidden) stopNetworkPolling();
  else if (networkPageOpen()) refreshNetworkSettings().then(scheduleNetworkPoll);
});
networkLimitFields().forEach(([input]) => input.addEventListener('input', renderNetworkMbps));
$('#netEnabled').addEventListener('change', syncNetworkSwitch);
$('#netProxyCopy').addEventListener('click', copyNetworkProxyExample);
$('#networkForm').addEventListener('submit', async (event) => {
  event.preventDefault();
  const form = event.target;
  // An empty field is no cap in that direction, which is not a cap of 0.
  const limit = (input) => (input.value.trim() === '' ? null : Number(input.value));
  const body = {
    enabled: form.elements.enabled.checked,
    download_limit_mb_s: limit(form.elements.download_limit_mb_s),
    upload_limit_mb_s: limit(form.elements.upload_limit_mb_s),
  };
  const wasEnabled = Boolean(network.status?.enabled);
  const button = $('#netSaveButton');
  network.saving = true; syncNetworkSaveButton(); button.textContent = t('netSaving');
  try {
    const status = await api('/api/settings/network', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    // A poll sent before the save would bring back the state before it.
    network.request += 1;
    Object.assign(network, { status, error: null, fill: false, loaded: true });
    fillNetworkForm(status);
    renderNetworkLive();
    toast(t(status.enabled ? (wasEnabled ? 'netSavedApplied' : 'netSavedOn') : (wasEnabled ? 'netSavedOff' : 'netSaved')));
  } catch (error) { toast(error.message); }
  finally { network.saving = false; syncNetworkSaveButton(); button.textContent = t('netSave'); }
});

async function initialize() {
  applyTranslations();
  try {
    const [settings, health, system] = await Promise.all([api('/api/settings'), api('/api/health'), api('/api/system')]);
    await setLanguage(settings.language, false);
    $('#healthDot').classList.toggle('ok', health.status === 'ok');
    $('#healthText').textContent = health.heretic_available ? t('serviceReady') : t('hereticMissing');
    $('#gpuInfo').textContent = system.gpu;
    $('#ollamaBaseUrl').value = system.ollama_base_url;
    ollamaModels.configure(system);
    $('#loraBaseUrl').value = system.ollama_base_url;
    $('#evalBaseUrl').value = system.ollama_base_url;
    if (!system.gguf_tools_available) $('#ollamaNotice').textContent = t('toolsMissing');
    ggufSplitAvailable = system.gguf_split_available !== false;
    if (repoGgufFiles.length) renderRepoGgufOptions();
    if (system.lm_eval_available === false) {
      $('#evalNotice').textContent = '目前映像缺少 lm-eval，請重新建置 WebUI image（docker compose up --build -d）後再執行評測。';
      const button = $('#evalSubmitButton'); button.disabled = true; button.dataset.unavailable = '1';
    }
    if (system.hf_token_saved) {
      $('#hfTokenHelp').textContent = t('tokenSaved'); $('#jobForm').elements.hf_token.placeholder = t('tokenSaved');
      $('#araHfTokenHelp').textContent = t('tokenSaved'); $('#araJobForm').elements.hf_token.placeholder = t('tokenSaved');
    }
  } catch (_) { $('#healthText').textContent = t('serviceError'); }
  await refreshJobs(); await refreshOutputs(); await refreshLoras(); await refreshOllamaImport(); await refreshLoraTask(); await refreshEvals(); await refreshEvalTask(); await refreshHereticVersion(false);
  state.poller = window.setInterval(async () => { await refreshJobs(); await pollLog(); await refreshTrialChart(); await refreshOllamaImport(); await refreshLoraTask(); await refreshEvalTask(); }, 2000);
}
initialize();
