// Uploading a stored output to Hugging Face, on the "模型與 Ollama" page: a form
// (opened from a stored model's button, an adapter on the LoRA page, or "新的上傳"),
// a confirmation built from the server's plan, and the running upload with its
// progress, log and Cancel. Loaded before app.js, which calls hfUpload.init()
// once, viewChanged() from showView(), render() when the language changes,
// decorateLibrary() after drawing the stored models or the LoRA list,
// outputBusy() for the delete and rename buttons the Ollama import poll enables
// again, and outputRenamed() after a stored model was renamed.
//
// Nothing is created or sent on Hugging Face before the user confirms: the form
// asks for a plan (the server reads the Hub but changes nothing), and the
// confirmation sends the same body with the plan's digest; the server answers
// plan_changed when its fresh plan is no longer that one, and the plan is shown
// again. The task lives on the server, so a reload finds it again. It is polled
// every 2 s while queued or running, only while the page is open and the tab is
// visible.
//
// Everything the server or the Hub sends (names, paths, card text, messages)
// goes through esc() or textContent. The token is never kept by the browser
// beyond the open form.

const hfUpload = (() => {
  const POLL_MS = 2000;
  const NAMESPACE_KEY = 'heretic-hf-namespace';
  const MAX_REPO_ID = 96;
  const MAX_GGUF = 64;
  const RATE_WINDOW_MS = 12000;
  const hf = {
    sources: null, sourcesError: null, sourcesRequest: 0, pendingOpen: null,
    task: null, taskError: null, taskRequest: 0, timer: 0, limiterOn: null, limiterCap: null, samples: [],
    // closed | form | plan
    step: 'closed', plan: null, body: null, planNotice: false, planError: null, formError: null,
    sending: '', planRequest: 0, cancelling: false,
    repoAuto: true, repoTouched: false, ggufTicks: new Map(), returnFocus: null, lastStarted: null,
  };
  const el = (selector) => document.querySelector(selector);
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (character) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[character]));
  const number = (value) => new Intl.NumberFormat(state.locale).format(value);
  const decimal = (value) => new Intl.NumberFormat(state.locale, { maximumFractionDigits: 2 }).format(value);
  const isActive = (task) => Boolean(task) && ['queued', 'running'].includes(task.status);
  const pageOpen = () => el('#ollamaView')?.classList.contains('active');
  const httpsUrl = (value) => (typeof value === 'string' && /^https:\/\/[^\s"'<>]+$/.test(value) ? value : '');
  // A key with no text of its own falls back to nothing rather than to its name.
  const optional = (key, variables) => { const text = t(key, variables); return text === key ? '' : text; };

  // fetch that never throws: { ok, status, data } or { ok: false, status, code, detail }.
  async function request(path, { method = 'GET', body } = {}) {
    try {
      const headers = { Accept: 'application/json' };
      if (body !== undefined) headers['Content-Type'] = 'application/json';
      const response = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
      const data = await response.json().catch(() => null);
      if (response.ok) return { ok: true, status: response.status, data };
      const detail = Array.isArray(data?.detail) ? data.detail.map((item) => item.msg).join(', ') : data?.detail;
      return { ok: false, status: response.status, code: data?.code || null, detail: detail || `HTTP ${response.status}` };
    } catch (error) {
      return { ok: false, status: 0, code: 'offline', detail: t('hfuOffline') };
    }
  }

  function storedNamespace() {
    try { return localStorage.getItem(NAMESPACE_KEY) || ''; } catch (_) { return ''; }
  }

  function rememberNamespace(repoId) {
    const namespace = String(repoId || '').split('/')[0];
    try { if (namespace) localStorage.setItem(NAMESPACE_KEY, namespace); } catch (_) { /* private window */ }
  }

  // --- what can be uploaded ---------------------------------------------------

  // Source keys: "o:<name>" for an output folder (model or adapter, with the GGUF
  // files made for it), "g:<name>" for a GGUF folder whose output is gone.
  function sourceEntry(key) {
    if (!hf.sources || !key) return null;
    const name = key.slice(2);
    if (key.startsWith('o:')) {
      const output = (hf.sources.outputs || []).find((item) => item.name === name);
      return output ? { key, name, type: output.type, size: output.size, fileCount: output.file_count, hasCard: Boolean(output.has_card), gguf: output.gguf || [], folder: true } : null;
    }
    const folder = (hf.sources.gguf_only || []).find((item) => item.name === name);
    return folder ? { key, name, type: 'gguf', gguf: folder.gguf || [], folder: false, hasCard: false } : null;
  }

  function keyForName(name) {
    if ((hf.sources?.outputs || []).some((item) => item.name === name)) return `o:${name}`;
    if ((hf.sources?.gguf_only || []).some((item) => item.name === name)) return `g:${name}`;
    return '';
  }

  async function loadSources() {
    const id = ++hf.sourcesRequest;
    const result = await request('/api/hf/upload/sources');
    if (id !== hf.sourcesRequest) return;
    if (result.ok && result.data && Array.isArray(result.data.outputs)) {
      hf.sources = result.data; hf.sourcesError = null;
    } else {
      hf.sourcesError = result.ok ? t('hfuBadAnswer') : result.detail;
    }
    renderSourceOptions();
    if (hf.pendingOpen && hf.sources) {
      const pending = hf.pendingOpen; hf.pendingOpen = null;
      applyOpen(pending);
    } else if (hf.step === 'form') renderFormDetails();
  }

  // --- the form ---------------------------------------------------------------

  function ggufLabel(file) {
    return optional(`hfuGgufKind_${file.kind}`) || file.kind || '';
  }

  function renderSourceOptions() {
    const select = el('#hfuSource');
    const previous = select.value;
    const status = el('#hfuSourceStatus');
    if (!hf.sources) {
      select.innerHTML = `<option value="">${esc(t(hf.sourcesError ? 'hfuSourcesUnavailable' : 'scanning'))}</option>`;
      status.hidden = !hf.sourcesError;
      status.textContent = hf.sourcesError ? t('hfuSourcesError', { error: hf.sourcesError }) : '';
      return;
    }
    status.hidden = true; status.textContent = '';
    const outputs = hf.sources.outputs || [];
    const ggufCount = (list) => (list.length ? ` · GGUF ×${list.length}` : '');
    const group = (labelKey, items, kind) => (items.length
      ? `<optgroup label="${esc(t(labelKey))}">${items.map((item) => (kind === 'o'
        ? `<option value="o:${esc(item.name)}">${esc(item.name)} · ${esc(formatBytes(item.size))}${ggufCount(item.gguf || [])}</option>`
        : `<option value="g:${esc(item.name)}">${esc(item.name)}${ggufCount(item.gguf || [])}</option>`)).join('')}</optgroup>`
      : '');
    const models = outputs.filter((item) => item.type !== 'adapter');
    const adapters = outputs.filter((item) => item.type === 'adapter');
    const only = hf.sources.gguf_only || [];
    if (!models.length && !adapters.length && !only.length) {
      select.innerHTML = `<option value="">${esc(t('hfuNoSources'))}</option>`;
      return;
    }
    select.innerHTML = `<option value="">${esc(t('hfuSourcePick'))}</option>`
      + group('hfuGroupModels', models, 'o') + group('hfuGroupAdapters', adapters, 'o') + group('hfuGroupGgufOnly', only, 'g');
    if (sourceEntry(previous)) select.value = previous;
  }

  function checkedValue(name) {
    return el(`#hfuForm input[name="${name}"]:checked`)?.value || '';
  }

  function ticksFor(entry) {
    if (!hf.ggufTicks.has(entry.key)) hf.ggufTicks.set(entry.key, new Set(entry.gguf.map((file) => file.path)));
    const ticks = hf.ggufTicks.get(entry.key);
    // Files that are gone from the folder are no longer ticked.
    [...ticks].forEach((path) => { if (!entry.gguf.some((file) => file.path === path)) ticks.delete(path); });
    return ticks;
  }

  function renderGgufList(entry) {
    const list = el('#hfuGgufList');
    const ticks = ticksFor(entry);
    list.innerHTML = entry.gguf.map((file, index) => `
      <label class="hfu-check"><input type="checkbox" value="${index}" ${ticks.has(file.path) ? 'checked' : ''}><span class="hfu-check-name">${esc(file.path)}</span><span class="hfu-check-meta">${esc(ggufLabel(file))} · ${esc(formatBytes(file.size))}</span></label>`).join('');
    renderGgufSummary(entry);
  }

  function renderGgufSummary(entry) {
    const ticks = ticksFor(entry);
    const size = entry.gguf.filter((file) => ticks.has(file.path)).reduce((total, file) => total + Number(file.size || 0), 0);
    el('#hfuGgufSummary').textContent = t('hfuGgufSelected', { count: number(ticks.size), size: formatBytes(size) });
  }

  function suggestRepo(entry, what) {
    const namespace = storedNamespace();
    if (!namespace || !entry) return '';
    const suffix = what === 'gguf' && !/gguf$/i.test(entry.name) ? '-GGUF' : '';
    let name = entry.name.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/-{2,}/g, '-').replace(/\.{2,}/g, '.');
    name = name.slice(0, Math.max(0, MAX_REPO_ID - namespace.length - 1 - suffix.length)).replace(/^[^A-Za-z0-9]+|[^A-Za-z0-9]+$/g, '');
    const value = `${namespace}/${name}${suffix}`;
    return name && !repoProblem(value) ? value : '';
  }

  // The contract's rules for namespace/name, one message per rule.
  function repoProblem(value) {
    if (!value) return t('hfuRepoEmpty');
    if (value.length > MAX_REPO_ID) return t('hfuRepoLong', { count: number(value.length), max: number(MAX_REPO_ID) });
    const parts = value.split('/');
    if (parts.length !== 2 || !parts[0] || !parts[1]) return t('hfuRepoFormat');
    if (parts.some((part) => /[^A-Za-z0-9._-]/.test(part))) return t('hfuRepoChars');
    if (parts.some((part) => !/^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$/.test(part))) return t('hfuRepoEdges');
    if (parts.some((part) => part.includes('--') || part.includes('..'))) return t('hfuRepoDouble');
    if (parts[1].endsWith('.git')) return t('hfuRepoGit');
    return '';
  }

  function baseProblem(value) {
    if (!value) return '';
    return /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/.test(value) && value.length <= MAX_REPO_ID ? '' : t('hfuBaseFormat');
  }

  function renderRepoError(force = false) {
    const input = el('#hfuRepo');
    const problem = repoProblem(input.value.trim());
    const show = Boolean(problem) && (force || hf.repoTouched);
    const note = el('#hfuRepoError');
    note.hidden = !show;
    note.textContent = show ? problem : '';
    input.setAttribute('aria-invalid', show ? 'true' : 'false');
    return problem;
  }

  function renderBaseError() {
    const input = el('#hfuBase');
    const problem = input.disabled ? '' : baseProblem(input.value.trim());
    const note = el('#hfuBaseError');
    note.hidden = !problem;
    note.textContent = problem;
    input.setAttribute('aria-invalid', problem ? 'true' : 'false');
    return problem;
  }

  // Everything in the form that depends on the chosen source, the language or
  // another field. Values the user chose are kept.
  function renderFormDetails() {
    const entry = sourceEntry(el('#hfuSource').value);
    const folderRadio = el('#hfuWhatFolder');
    const ggufRadio = el('#hfuWhatGguf');
    folderRadio.disabled = !entry?.folder;
    ggufRadio.disabled = !entry?.gguf.length;
    if (entry && folderRadio.checked && folderRadio.disabled) ggufRadio.checked = true;
    if (entry && ggufRadio.checked && ggufRadio.disabled && !folderRadio.disabled) folderRadio.checked = true;
    const what = checkedValue('what');
    el('#hfuWhatFolderTitle').textContent = t(entry?.type === 'adapter' ? 'hfuWhatAdapter' : 'hfuWhatModel');
    el('#hfuWhatFolderHelp').textContent = !entry ? t('hfuWhatFolderHint')
      : entry.folder ? t('hfuFolderHelp', { count: number(entry.fileCount || 0), size: formatBytes(entry.size) }) : t('hfuFolderGone');
    el('#hfuWhatGgufHelp').textContent = !entry ? t('hfuWhatGgufHint')
      : entry.gguf.length ? t('hfuGgufCount', { count: number(entry.gguf.length), size: formatBytes(entry.gguf.reduce((total, file) => total + Number(file.size || 0), 0)) })
        : t('hfuGgufNone');
    const showGguf = Boolean(entry) && what === 'gguf' && entry.gguf.length > 0;
    el('#hfuGguf').hidden = !showGguf;
    if (showGguf) renderGgufList(entry); else el('#hfuGgufList').innerHTML = '';
    // A folder card exists only for an output folder that has a README.md.
    const card = el('#hfuCard');
    const folderCard = card.querySelector('option[value="folder"]');
    folderCard.disabled = !(entry?.folder && entry.hasCard && what === 'output');
    if (folderCard.disabled && card.value === 'folder') card.value = 'auto';
    let cardNote = '';
    if (entry && what === 'gguf') cardNote = t('hfuCardNoFolderGguf');
    else if (entry?.folder && !entry.hasCard) cardNote = t('hfuCardNoFolderCard');
    el('#hfuCardNote').hidden = !cardNote;
    el('#hfuCardNote').textContent = cardNote;
    const baseUsed = ['auto', 'generated'].includes(card.value);
    el('#hfuBaseField').hidden = !baseUsed;
    const omit = el('#hfuBaseOmit');
    el('#hfuBase').disabled = !baseUsed || omit.checked;
    // The suggestion of the last plan, while the form is still about the same output.
    const suggestion = hf.plan && hf.plan.output_name === entry?.name ? hf.plan.card?.base_model_suggestion : null;
    el('#hfuBase').placeholder = suggestion ? t('hfuBaseSuggested', { name: suggestion }) : t('hfuBaseAuto');
    renderBaseError();
    // Private is preselected; public says plainly what it means.
    const isPublic = checkedValue('visibility') === 'public';
    el('#hfuPublicWarning').hidden = !isPublic;
    el('#hfuExtrasField').classList.toggle('armed', el('#hfuExtras').checked);
    // The token field: required while none is stored.
    const saved = Boolean(hf.sources?.token_saved);
    const token = el('#hfuToken');
    token.required = Boolean(hf.sources) && !saved;
    el('#hfuTokenLabel').textContent = t(saved ? 'hfuTokenOptional' : 'hfuTokenRequired');
    el('#hfuTokenHelp').textContent = t(saved ? 'hfuTokenHelpSaved' : 'hfuTokenHelpNew');
    token.placeholder = saved ? t('hfuTokenPlaceholderSaved') : 'hf_…';
    if (hf.repoAuto && entry) {
      const suggested = suggestRepo(entry, what);
      el('#hfuRepo').value = suggested;
    }
    renderRepoError();
    renderFormError();
    renderFormBusy();
  }

  // The part of the form a poll may change: it leaves the fields alone.
  function renderFormBusy() {
    el('#hfuFormBusy').hidden = !isActive(hf.task);
    el('#hfuReviewButton').disabled = Boolean(hf.sending);
    el('#hfuReviewButton').textContent = t(hf.sending === 'plan' ? 'hfuReviewing' : 'hfuReview');
  }

  // What is wrong with the form, with the field to put the keyboard on.
  function formProblem() {
    const select = el('#hfuSource');
    const entry = sourceEntry(select.value);
    if (!entry) return { message: t(hf.sources ? 'hfuPickSource' : 'hfuSourcesUnavailable'), focus: select };
    const what = checkedValue('what');
    if (what === 'gguf') {
      const count = ticksFor(entry).size;
      if (!count) return { message: t('hfuGgufPickOne'), focus: el('#hfuGgufList input') };
      if (count > MAX_GGUF) return { message: t('hfuGgufTooMany', { max: number(MAX_GGUF) }), focus: el('#hfuGgufList input') };
    }
    const repoIssue = renderRepoError(true);
    if (repoIssue) return { message: repoIssue, focus: el('#hfuRepo') };
    const baseIssue = renderBaseError();
    if (baseIssue) return { message: baseIssue, focus: el('#hfuBase') };
    if (el('#hfuToken').required && !el('#hfuToken').value.trim()) return { message: t('hfuTokenMissing'), focus: el('#hfuToken') };
    return null;
  }

  function formBody() {
    const entry = sourceEntry(el('#hfuSource').value);
    const what = checkedValue('what');
    const card = el('#hfuCard').value;
    const ticks = ticksFor(entry);
    let base = null;
    if (['auto', 'generated'].includes(card)) base = el('#hfuBaseOmit').checked ? '' : (el('#hfuBase').value.trim() || null);
    return {
      source: what,
      output_name: entry.name,
      gguf_files: what === 'gguf' ? entry.gguf.map((file) => file.path).filter((path) => ticks.has(path)) : [],
      repo_id: el('#hfuRepo').value.trim(),
      // Private unless public was chosen, sent as an explicit value either way.
      private: checkedValue('visibility') !== 'public',
      model_card: card,
      card_base_model: base,
      delete_remote_extras: el('#hfuExtras').checked,
      hf_token: el('#hfuToken').value.trim() || null,
    };
  }

  // A refused plan or start: the server's sentence, then what to do next.
  function errorHtml(error) {
    if (!error) return '';
    const next = error.code ? optional(`hfuNext_${error.code}`) : '';
    return `<strong>${esc(error.detail)}</strong>${next ? `<p>${esc(next)}</p>` : ''}`;
  }

  function renderFormError() {
    const box = el('#hfuFormError');
    box.hidden = !hf.formError;
    box.innerHTML = errorHtml(hf.formError);
  }

  function focusForCode(code) {
    const target = {
      no_token: '#hfuToken', token_invalid: '#hfuToken', token_read_only: '#hfuToken',
      namespace_mismatch: '#hfuRepo', invalid_repo_id: '#hfuRepo', card_missing: '#hfuCard',
      invalid_selection: '#hfuSource', not_found: '#hfuSource', nothing_to_upload: '#hfuSource',
    }[code];
    if (target) el(target)?.focus();
  }

  async function review(event) {
    event.preventDefault();
    if (hf.sending) return;
    const problem = formProblem();
    if (problem) {
      hf.formError = { detail: problem.message };
      renderFormError();
      problem.focus?.focus();
      return;
    }
    const body = formBody();
    hf.formError = null;
    hf.sending = 'plan';
    renderFormDetails();
    const id = ++hf.planRequest;
    const result = await request('/api/hf/upload/plan', { method: 'POST', body });
    if (id !== hf.planRequest) return;
    hf.sending = '';
    if (!result.ok) {
      hf.formError = result;
      renderFormDetails();
      focusForCode(result.code);
      if (['not_found', 'invalid_selection'].includes(result.code)) loadSources();
      return;
    }
    hf.plan = result.data; hf.body = body; hf.planNotice = false; hf.planError = null;
    hf.step = 'plan';
    renderStep();
    // A typed token is stored once Hugging Face accepted it.
    if (body.hf_token) loadSources();
    const heading = el('#hfuPlanHeading');
    heading?.scrollIntoView({ block: 'start', behavior: 'smooth' });
    heading?.focus({ preventScroll: true });
  }

  // --- the confirmation -------------------------------------------------------

  function visibilityText(isPrivate) {
    if (isPrivate === true) return t('hfuPrivate');
    if (isPrivate === false) return t('hfuPublic');
    return '—';
  }

  function cutNote(shown, count) {
    return count > shown ? `<p class="hfu-cut">${esc(t('hfuPlanListCut', { shown: number(shown), count: number(count) }))}</p>` : '';
  }

  function pathList(paths) {
    return `<ul class="hfu-paths">${paths.map((path) => `<li>${esc(path)}</li>`).join('')}</ul>`;
  }

  function limiterText(limiter) {
    if (!limiter?.active) return t('hfuPlanLimiterOff');
    const cap = Number(limiter.upload_limit_mb_s);
    if (limiter.upload_limit_mb_s === null || limiter.upload_limit_mb_s === undefined || !Number.isFinite(cap)) return t('hfuPlanLimiterNoCap');
    return t('hfuPlanLimiterCap', { mbs: decimal(cap), mbps: decimal(cap * 8) });
  }

  function renderPlan() {
    const box = el('#hfuPlan');
    const plan = hf.plan;
    if (!plan) { box.innerHTML = ''; return; }
    const isPublic = plan.visibility_after === 'public';
    const repoLink = httpsUrl(plan.repo_url);
    const repoName = esc(plan.repo_id);
    const repoText = plan.repo?.exists && repoLink
      ? `<a href="${esc(repoLink)}" target="_blank" rel="noopener noreferrer">${repoName}</a>` : repoName;
    const source = plan.source === 'gguf'
      ? t('hfuPlanSourceGguf', { name: plan.output_name, count: number((plan.files || []).filter((file) => file.kind === 'gguf').length) })
      : t(plan.output_type === 'adapter' ? 'hfuPlanSourceAdapter' : 'hfuPlanSourceModel', { name: plan.output_name });
    const facts = [
      ['hfuPlanRepo', `${repoText}<small>${esc(plan.repo?.exists ? t('hfuPlanRepoExisting', { count: number(plan.repo.file_count ?? 0) }) : t('hfuPlanRepoNew'))}</small>`, ''],
      ['hfuPlanVisibilityNow', esc(plan.repo?.exists ? visibilityText(plan.repo.private) : t('hfuPlanNotCreated')), ''],
      ['hfuPlanVisibilityAfter', `<strong>${esc(visibilityText(!isPublic))}</strong>`, isPublic ? 'public' : ''],
      ['hfuPlanAccount', esc(plan.token_user || '—'), ''],
      ['hfuPlanSize', esc(t('hfuPlanTotal', { count: number(plan.file_count), size: formatBytes(plan.total_bytes) })), ''],
    ].map(([key, value, extra]) => `<div class="${extra}"><dt>${esc(t(key))}</dt><dd>${value}</dd></div>`).join('');
    const dangerCodes = ['public_repo', 'deletes_remote', 'private_quota', 'large_file', 'downloaded_model'];
    const warnings = (plan.warnings || []).length
      ? `<ul class="hfu-warnings" aria-label="${esc(t('hfuPlanWarnings'))}">${plan.warnings.map((warning) => `<li class="${dangerCodes.includes(warning.code) ? 'danger' : ''}">${esc(warning.message)}</li>`).join('')}</ul>`
      : '';
    const kind = (file) => optional(`hfuKind_${file.kind}`) || file.kind || '';
    const rows = (plan.files || []).map((file) => `<tr><td>${esc(file.path)}${file.generated ? ` <span class="hfu-tag">${esc(t('hfuPlanGenerated'))}</span>` : ''}</td><td>${esc(kind(file))}</td><td>${esc(formatBytes(file.size))}</td></tr>`).join('');
    const files = `
      <div class="hfu-block">
        <div class="hfu-block-head"><h4>${esc(t('hfuPlanFiles'))}</h4><span>${esc(t('hfuPlanTotal', { count: number(plan.file_count), size: formatBytes(plan.total_bytes) }))}</span></div>
        <div class="hfu-file-box" tabindex="0" role="region" aria-label="${esc(t('hfuPlanFiles'))}"><table class="hfu-files"><thead><tr><th>${esc(t('hfuPlanFile'))}</th><th>${esc(t('hfuPlanKind'))}</th><th>${esc(t('hfuPlanFileSize'))}</th></tr></thead><tbody>${rows}</tbody></table></div>
      </div>`;
    const skipped = plan.skipped_count
      ? `<details class="hfu-details"><summary>${esc(t('hfuPlanSkipped', { count: number(plan.skipped_count) }))}</summary><ul class="hfu-paths">${(plan.skipped || []).map((item) => `<li>${esc(item.path)}<span>${esc(item.reason)}</span></li>`).join('')}</ul>${cutNote((plan.skipped || []).length, plan.skipped_count)}</details>`
      : '';
    const overwrites = plan.overwrite_count
      ? `<details class="hfu-details"><summary>${esc(t('hfuPlanOverwrites', { count: number(plan.overwrite_count) }))}</summary>${pathList(plan.overwrites || [])}${cutNote((plan.overwrites || []).length, plan.overwrite_count)}</details>`
      : '';
    let remote = '';
    if (plan.remote_only_count && plan.delete_remote_extras) {
      remote = `<div class="hfu-delete-box"><strong>${esc(t('hfuPlanRemoteDelete', { count: number(plan.remote_only_count) }))}</strong>${pathList(plan.remote_only || [])}${cutNote((plan.remote_only || []).length, plan.remote_only_count)}</div>`;
    } else if (plan.remote_only_count) {
      remote = `<details class="hfu-details"><summary>${esc(t('hfuPlanRemoteKeep', { count: number(plan.remote_only_count) }))}</summary>${pathList(plan.remote_only || [])}${cutNote((plan.remote_only || []).length, plan.remote_only_count)}</details>`;
    } else if (plan.repo?.exists && plan.delete_remote_extras) {
      remote = `<p class="hfu-line">${esc(t('hfuPlanRemoteNothing'))}</p>`;
    }
    const card = plan.card || {};
    const cardSource = optional(`hfuCardSource_${card.source}`) || card.source || '';
    const baseLine = ['folder', 'generated'].includes(card.source)
      ? `<p class="hfu-line">${esc(card.base_model ? t('hfuPlanBaseModel', { name: card.base_model }) : t('hfuPlanBaseModelNone'))}</p>` : '';
    const cardText = card.text
      ? `<details class="hfu-text" ${card.source === 'generated' ? 'open' : ''}><summary>${esc(t('hfuPlanCardText'))}</summary><pre>${esc(card.text)}</pre>${card.truncated ? `<p class="hfu-cut">${esc(t('hfuPlanCardTruncated'))}</p>` : ''}</details>`
      : '';
    const blocked = isActive(hf.task);
    box.innerHTML = `
      <h3 id="hfuPlanHeading" tabindex="-1">${esc(t('hfuPlanTitle'))}</h3>
      <p class="hfu-route">${esc(source)} → <strong>${repoName}</strong></p>
      ${hf.planNotice ? `<div class="hfu-changed" role="status">${esc(t('hfuPlanChanged'))}</div>` : ''}
      <dl class="hfu-facts">${facts}</dl>
      ${isPublic ? `<div class="hfu-public-banner">${esc(t('hfuPlanPublicNow'))}</div>` : ''}
      ${warnings}
      ${files}
      ${skipped}${overwrites}${remote}
      <div class="hfu-block">
        <div class="hfu-block-head"><h4>${esc(t('hfuPlanCard'))}</h4></div>
        <p class="hfu-line">${esc(cardSource)}</p>${baseLine}${cardText}
      </div>
      <p class="hfu-note">${esc(limiterText(plan.limiter))}</p>
      <p class="hfu-note">${esc(t('hfuPlanLocal'))}</p>
      <div class="hfu-error" role="alert" ${hf.planError ? '' : 'hidden'}>${errorHtml(hf.planError)}</div>
      <div class="form-actions hfu-actions">
        <p>${esc(t(blocked ? 'hfuUploadBlocked' : 'hfuConfirmNote'))}</p>
        <div class="hfu-buttons">
          <button type="button" class="secondary" data-hfu-action="back" ${hf.sending ? 'disabled' : ''}>${esc(t('hfuBack'))}</button>
          <button type="button" class="primary" data-hfu-action="confirm" ${hf.sending || blocked ? 'disabled' : ''}>${esc(t(hf.sending === 'start' ? 'hfuStarting' : (isPublic ? 'hfuConfirmPublic' : 'hfuConfirm')))}</button>
        </div>
      </div>`;
  }

  async function confirmStart() {
    if (hf.sending || !hf.plan || !hf.body) return;
    hf.sending = 'start'; hf.planError = null;
    renderPlan();
    const id = hf.planRequest;
    const body = hf.body;
    const result = await request('/api/hf/upload', { method: 'POST', body: { ...body, plan_digest: hf.plan.digest } });
    if (id !== hf.planRequest) return;
    if (result.ok) {
      hf.sending = '';
      const repoId = hf.plan.repo_id;
      rememberNamespace(repoId);
      hf.lastStarted = { id: result.data?.id, body: { ...body, hf_token: null } };
      if (result.data && typeof result.data === 'object') { hf.task = result.data; hf.samples = []; }
      closeFlow(false);
      toast(t('hfuStarted', { repo: repoId }));
      renderTask();
      decorateLibrary();
      el('#hfuTask').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      loadSources();
      refreshTask().then(schedulePoll);
      return;
    }
    if (result.code === 'plan_changed') {
      // Ask again with the same choices; what changed is in the new plan.
      const fresh = await request('/api/hf/upload/plan', { method: 'POST', body });
      if (id !== hf.planRequest) return;
      hf.sending = '';
      if (fresh.ok) { hf.plan = fresh.data; hf.planNotice = true; hf.planError = null; } else { hf.planError = fresh; }
      renderPlan();
      const heading = el('#hfuPlanHeading');
      heading?.scrollIntoView({ block: 'start', behavior: 'smooth' });
      heading?.focus({ preventScroll: true });
      return;
    }
    hf.sending = '';
    hf.planError = result;
    renderPlan();
    if (result.code === 'busy') refreshTask().then(schedulePoll);
    el('#hfuPlan .hfu-error')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }

  function backToForm() {
    if (hf.sending) return;
    hf.step = 'form';
    hf.planError = null;
    renderStep();
    el('#hfuReviewButton').focus();
  }

  // --- opening and closing ------------------------------------------------------

  function renderStep() {
    el('#hfuForm').hidden = hf.step !== 'form';
    el('#hfuPlan').hidden = hf.step !== 'plan';
    el('#hfuNewButton').hidden = hf.step !== 'closed';
    if (hf.step === 'form') renderFormDetails();
    if (hf.step === 'plan') renderPlan(); else el('#hfuPlan').innerHTML = '';
  }

  function closeFlow(restoreFocus = true) {
    hf.planRequest += 1;
    hf.step = 'closed'; hf.plan = null; hf.body = null; hf.planNotice = false; hf.planError = null; hf.formError = null; hf.sending = '';
    el('#hfuToken').value = '';
    renderStep();
    const target = restoreFocus && hf.returnFocus && document.body.contains(hf.returnFocus) ? hf.returnFocus : null;
    hf.returnFocus = null;
    if (restoreFocus) (target || el('#hfuNewButton')).focus();
  }

  // prefill: { name, what, gguf, repo, card, base } from a stored output's
  // button (name only) or from "upload the same again".
  function open(prefill = {}, trigger = null) {
    if (!pageOpen()) showView('ollama');
    hf.returnFocus = trigger;
    // An output made since the list was read is found after reading it again.
    if (!hf.sources || (prefill.name && !keyForName(prefill.name))) { hf.pendingOpen = prefill; loadSources(); }
    applyOpen(prefill);
  }

  function applyOpen(prefill) {
    hf.planRequest += 1;
    const form = el('#hfuForm');
    form.reset();
    hf.step = 'form'; hf.plan = null; hf.body = null; hf.planError = null; hf.formError = null; hf.sending = '';
    hf.repoAuto = !prefill.repo; hf.repoTouched = false;
    el('#hfuBaseOmit').checked = false;
    const key = prefill.name ? keyForName(prefill.name) : '';
    el('#hfuSource').value = key;
    // A fresh form ticks every GGUF file again.
    hf.ggufTicks.clear();
    if (prefill.what === 'gguf' && sourceEntry(key)?.gguf.length) el('#hfuWhatGguf').checked = true;
    if (key && Array.isArray(prefill.gguf) && prefill.gguf.length) hf.ggufTicks.set(key, new Set(prefill.gguf));
    if (prefill.repo) el('#hfuRepo').value = prefill.repo;
    if (prefill.card && el(`#hfuCard option[value="${prefill.card}"]`)) el('#hfuCard').value = prefill.card;
    if (prefill.base === '') el('#hfuBaseOmit').checked = true;
    else if (prefill.base) el('#hfuBase').value = prefill.base;
    renderStep();
    form.scrollIntoView({ block: 'start', behavior: 'smooth' });
    const focus = !key ? el('#hfuSource') : el('#hfuRepo');
    focus.focus({ preventScroll: true });
  }

  function openAgain() {
    const task = hf.task;
    if (!task) return;
    const started = hf.lastStarted?.id === task.id ? hf.lastStarted.body : null;
    open({
      name: task.output_name, what: task.source, gguf: task.gguf_files || [], repo: task.repo_id,
      card: started?.model_card, base: started?.card_base_model,
    }, el('#hfuRetryButton'));
  }

  // --- the running upload -------------------------------------------------------

  function stopPolling() {
    window.clearTimeout(hf.timer);
    hf.timer = 0;
  }

  function schedulePoll() {
    stopPolling();
    if (!isActive(hf.task) || document.hidden || !pageOpen()) return;
    hf.timer = window.setTimeout(async () => {
      hf.timer = 0;
      await refreshTask();
      schedulePoll();
    }, POLL_MS);
  }

  // Whether the limiter is on now and its upload cap: an upload that started
  // with it follows the cap and is freed when it is switched off; one that
  // started without it is not capped by switching it on.
  async function refreshLimiter() {
    const result = await request('/api/settings/network');
    hf.limiterOn = result.ok ? Boolean(result.data?.active) : null;
    const cap = Number(result.data?.upload_limit_mb_s);
    hf.limiterCap = result.ok && result.data?.upload_limit_mb_s !== null && Number.isFinite(cap) ? cap : null;
  }

  function limitText(task) {
    if (!task.limited) return t(hf.limiterOn ? 'hfuNotLimitedOn' : 'hfuNotLimited');
    if (hf.limiterOn === false) return t('hfuLimitedOff');
    if (hf.limiterOn && hf.limiterCap !== null) return t('hfuLimitedCap', { mbs: decimal(hf.limiterCap), mbps: decimal(hf.limiterCap * 8) });
    if (hf.limiterOn) return t('hfuLimitedNoCap');
    return t('hfuLimited');
  }

  function noteSample(task) {
    if (!task || task.status !== 'running') { hf.samples = []; return; }
    const now = Date.now();
    const bytes = Number(task.bytes_transferred);
    if (!Number.isFinite(bytes)) return;
    if (hf.samples.length && (hf.samples[0].id !== task.id || bytes < hf.samples[hf.samples.length - 1].bytes)) hf.samples = [];
    hf.samples.push({ id: task.id, time: now, bytes });
    hf.samples = hf.samples.filter((sample) => now - sample.time <= RATE_WINDOW_MS);
  }

  // Bytes per second sent over the network, from the polls of the last seconds.
  function currentRate() {
    if (hf.samples.length < 2) return null;
    const first = hf.samples[0]; const last = hf.samples[hf.samples.length - 1];
    const seconds = (last.time - first.time) / 1000;
    return seconds >= 3 ? (last.bytes - first.bytes) / seconds : null;
  }

  async function refreshTask() {
    const id = ++hf.taskRequest;
    const result = await request('/api/hf/upload');
    if (id !== hf.taskRequest) return;
    if (!result.ok) {
      hf.taskError = result.detail;
      renderTask();
      return;
    }
    const previous = hf.task;
    hf.task = result.data && typeof result.data === 'object' ? result.data : null;
    hf.taskError = null;
    noteSample(hf.task);
    if (isActive(hf.task)) await refreshLimiter();
    if (id !== hf.taskRequest) return;
    renderTask();
    decorateLibrary();
    if (hf.step === 'form') renderFormBusy();
    if (hf.step === 'plan' && isActive(previous) !== isActive(hf.task)) renderPlan();
    const finished = previous && hf.task && previous.id === hf.task.id && isActive(previous) && !isActive(hf.task);
    if (finished) toast(t(hf.task.status === 'completed' ? 'hfuCompleted' : 'hfuToastStopped', { repo: hf.task.repo_id }));
  }

  function taskTitle(task) {
    const what = task.source === 'gguf' ? ` · GGUF ×${number((task.gguf_files || []).length || task.files_total || 0)}` : '';
    return `${task.output_name}${what} → ${task.repo_id}`;
  }

  function statTile(label, value, sub = '') {
    return `<div class="hfu-stat"><span>${esc(label)}</span><strong>${esc(value)}</strong><small>${esc(sub)}</small></div>`;
  }

  function renderTask() {
    const panel = el('#hfuTask');
    const task = hf.task;
    const statusLine = el('#hfuTaskError');
    statusLine.hidden = !hf.taskError;
    statusLine.textContent = hf.taskError ? t('hfuLoadError', { error: hf.taskError }) : '';
    panel.hidden = !task;
    if (!task) return;
    const active = isActive(task);
    const badge = el('#hfuTaskStatus');
    badge.className = `status-badge ${task.status}`;
    badge.textContent = statusLabel(task.status);
    el('#hfuTaskTitle').textContent = taskTitle(task);
    el('#hfuTaskTitle').title = taskTitle(task);
    const total = Number(task.bytes_total) || 0;
    const done = Number(task.bytes_completed) || 0;
    const percent = task.status === 'completed' ? 100 : (total ? Math.min(100, Math.floor(done * 100 / total)) : 0);
    const phase = optional(`hfuPhase_${task.phase}`) || task.phase || '';
    el('#hfuTaskPhase').textContent = total ? `${phase} · ${percent}%` : phase;
    el('#hfuTaskBar').style.width = `${percent}%`;
    el('#hfuTaskProgress').setAttribute('aria-valuenow', String(percent));
    const rate = active ? currentRate() : null;
    el('#hfuTaskStats').innerHTML = [
      statTile(t('hfuStatProcessed'), total ? `${formatBytes(done)} / ${formatBytes(total)}` : '—', total ? `${percent}%` : ''),
      statTile(t('hfuStatSent'), formatBytes(task.bytes_transferred || 0), rate !== null ? t('hfuStatRate', { rate: decimal(Math.max(0, rate) / 1e6) }) : ''),
      statTile(t('hfuStatFiles'), `${number(task.files_committed || 0)} / ${number(task.files_total || 0)}`,
        task.group_count ? t('hfuStatPart', { index: number(task.group_index || 0), count: number(task.group_count) }) : ''),
    ].join('');
    const current = (task.current_files || []).filter(Boolean);
    const currentLine = el('#hfuTaskCurrent');
    currentLine.hidden = !active || !current.length;
    currentLine.textContent = current.length
      ? t('hfuCurrentFiles', { files: current.slice(0, 3).join(', ') + (current.length > 3 ? ` +${number(current.length - 3)}` : '') }) : '';
    const limit = el('#hfuTaskLimit');
    limit.hidden = !active;
    limit.classList.toggle('warn', active && task.limited === false && hf.limiterOn === true);
    limit.textContent = active ? limitText(task) : '';
    el('#hfuTaskOutcome').innerHTML = outcomeHtml(task);
    el('#hfuTaskOutcome').hidden = active;
    el('#hfuCancelRow').hidden = !active;
    el('#hfuDoneRow').hidden = active;
    const cancel = el('#hfuCancelButton');
    cancel.disabled = hf.cancelling;
    cancel.textContent = t(hf.cancelling ? 'hfuCancelling' : 'hfuCancel');
    const consoleElement = el('#hfuConsole');
    const nearBottom = consoleElement.scrollHeight - consoleElement.scrollTop - consoleElement.clientHeight < 80;
    const log = task.log || t('hfuNoLog');
    if (consoleElement.textContent !== log) consoleElement.textContent = log;
    if (nearBottom) consoleElement.scrollTop = consoleElement.scrollHeight;
  }

  function outcomeHtml(task) {
    if (isActive(task)) return '';
    const repoLink = httpsUrl(task.repo_url);
    const link = (url, text) => (url ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(text)}</a>` : '');
    if (task.status === 'completed') {
      const commit = httpsUrl(task.commit_url);
      const links = [link(repoLink, t('hfuOpenRepo', { repo: task.repo_id })), link(commit, t('hfuOpenCommit'))].filter(Boolean).join(' · ');
      return `<div class="hfu-outcome ok"><strong>${esc(t('hfuCompleted', { repo: task.repo_id }))}</strong>
        ${links ? `<p>${links}</p>` : ''}
        ${task.repo_created ? `<p>${esc(t('hfuRepoCreated', { visibility: visibilityText(task.private !== false) }))}</p>` : ''}
        ${task.deleted_remote ? `<p>${esc(t('hfuDeletedRemote', { count: number(task.deleted_remote) }))}</p>` : ''}</div>`;
    }
    const cancelled = task.status === 'cancelled';
    const code = task.error_code && task.error_code !== 'cancelled' ? task.error_code : '';
    const next = code ? optional(`hfuNext_${code}`) : '';
    const committed = Number(task.files_committed) || 0;
    const repoNote = repoLink && (committed || task.repo_created) ? `<p>${link(repoLink, t('hfuOpenRepoPartial', { repo: task.repo_id }))}</p>` : '';
    return `<div class="hfu-outcome error"><strong>${esc(t(cancelled ? 'hfuCancelledTitle' : 'hfuFailedTitle'))}</strong>
      ${task.error && !cancelled ? `<p>${esc(task.error)}</p>` : ''}
      ${next ? `<p>${esc(next)}</p>` : ''}
      <p>${esc(t('hfuResume', { count: number(committed) }))}</p>${repoNote}</div>`;
  }

  async function cancelUpload() {
    if (hf.cancelling || !isActive(hf.task)) return;
    hf.cancelling = true;
    renderTask();
    const result = await request('/api/hf/upload/cancel', { method: 'POST' });
    hf.cancelling = false;
    if (result.ok && result.data && typeof result.data === 'object') {
      hf.taskRequest += 1;
      hf.task = result.data;
      noteSample(hf.task);
    } else if (!result.ok) {
      toast(result.detail);
    }
    renderTask();
    decorateLibrary();
    await refreshTask();
    schedulePoll();
  }

  // --- the stored models and adapters ---------------------------------------------

  function outputBusy(name) {
    return isActive(hf.task) && hf.task.output_name === name;
  }

  // The upload buttons of the stored models (and of adapters on the LoRA page),
  // which output is being uploaded, and its delete and rename buttons, which
  // the server refuses.
  function decorateLibrary() {
    const active = isActive(hf.task);
    document.querySelectorAll('[data-hfu-output]').forEach((button) => {
      button.disabled = active;
      button.title = active ? t('hfuUploadBlocked') : t('hfuAction', { name: button.dataset.hfuOutput });
      button.setAttribute('aria-label', button.title);
      const card = button.closest('.model-card');
      const copy = card?.querySelector('.model-copy');
      let badge = copy?.querySelector('.hfu-card-badge');
      const busy = outputBusy(button.dataset.hfuOutput);
      if (busy && copy && !badge) {
        badge = document.createElement('small');
        badge.className = 'hfu-card-badge';
        copy.append(badge);
      }
      if (busy && badge) {
        const total = Number(hf.task.bytes_total) || 0;
        const percent = total ? Math.min(100, Math.floor((Number(hf.task.bytes_completed) || 0) * 100 / total)) : null;
        badge.textContent = percent === null ? t('hfuCardBusy', { repo: hf.task.repo_id }) : t('hfuCardBusyPercent', { repo: hf.task.repo_id, percent });
      } else if (badge) badge.remove();
    });
    document.querySelectorAll('[data-delete-output], [data-delete-lora][data-lora-source="outputs"], [data-rename-output]').forEach((button) => {
      const name = button.dataset.deleteOutput ?? button.dataset.deleteLora ?? button.dataset.renameOutput;
      if (outputBusy(name)) {
        button.disabled = true;
        button.dataset.hfuBlocked = '1';
        button.title = t(button.dataset.renameOutput === undefined ? 'hfuDeleteBlocked' : 'outRenameBlockedUpload');
      } else if (button.dataset.hfuBlocked) {
        delete button.dataset.hfuBlocked;
        button.disabled = false;
        button.title = button.getAttribute('aria-label') || '';
      }
    });
    el('#hfuNewButton').disabled = active;
    el('#hfuNewButton').title = active ? t('hfuUploadBlocked') : '';
  }

  // The GGUF files converted for an output are named after it ("<name>-Q4_K_M.gguf"),
  // and the server renames them with the output.
  function renamedPath(path, from, to) {
    const parts = path.split('/');
    const file = parts.pop();
    const renamed = file.startsWith(`${from}-`) || file.startsWith(`${from}.`) ? to + file.slice(from.length) : file;
    return [...parts, renamed].join('/');
  }

  // A stored output was renamed (app.js, once the server answered): what the
  // flow holds under the old name follows it, and the sources and the task
  // (whose record the server rewrote) are read again. A plan made for the old
  // folder is dropped: the form asks to review the upload again.
  function outputRenamed(from, to) {
    const oldKey = `o:${from}`;
    const newKey = `o:${to}`;
    // Until the fresh list arrives, the one held is shown under the new name.
    const listed = (hf.sources?.outputs || []).find((item) => item.name === from);
    if (listed) {
      listed.name = to;
      listed.gguf = (listed.gguf || []).map((file) => ({ ...file, path: renamedPath(file.path, from, to) }));
    }
    const ticks = hf.ggufTicks.get(oldKey);
    if (ticks) {
      hf.ggufTicks.delete(oldKey);
      hf.ggufTicks.set(newKey, new Set([...ticks].map((path) => renamedPath(path, from, to))));
    }
    if (hf.pendingOpen?.name === from) hf.pendingOpen.name = to;
    const select = el('#hfuSource');
    const chosen = select.value === oldKey;
    renderSourceOptions();
    if (chosen && sourceEntry(newKey)) select.value = newKey;
    if (hf.step === 'plan' && hf.body?.output_name === from && !hf.sending) {
      hf.planRequest += 1;
      hf.step = 'form'; hf.plan = null; hf.body = null; hf.planNotice = false; hf.planError = null;
      hf.formError = { detail: t('outRenameHfuReview', { from, to }) };
      renderStep();
    } else if (hf.step === 'form') {
      // The last plan's base_model suggestion still belongs to this output.
      if (hf.plan?.output_name === from) hf.plan.output_name = to;
      renderFormDetails();
    }
    loadSources();
    refreshTask();
  }

  // --- hooks for app.js -----------------------------------------------------------

  function viewChanged(name) {
    if (name === 'ollama') {
      loadSources();
      refreshTask().then(schedulePoll);
    } else stopPolling();
  }

  function render() {
    renderSourceOptions();
    renderStep();
    renderTask();
    decorateLibrary();
  }

  function init() {
    el('#hfuForm').addEventListener('submit', review);
    el('#hfuNewButton').addEventListener('click', (event) => open({}, event.currentTarget));
    el('#hfuCloseButton').addEventListener('click', () => closeFlow());
    el('#hfuSource').addEventListener('change', () => { hf.formError = null; renderFormDetails(); });
    el('#hfuForm').addEventListener('change', (event) => {
      const target = event.target;
      if (target.closest('#hfuGgufList')) {
        const entry = sourceEntry(el('#hfuSource').value);
        const file = entry?.gguf[Number(target.value)];
        if (!file) return;
        const ticks = ticksFor(entry);
        if (target.checked) ticks.add(file.path); else ticks.delete(file.path);
        renderGgufSummary(entry);
        return;
      }
      if (['what', 'visibility', 'model_card', 'delete_remote_extras', 'base_omit'].includes(target.name)) renderFormDetails();
    });
    el('#hfuRepo').addEventListener('input', () => { hf.repoAuto = false; renderRepoError(); });
    el('#hfuRepo').addEventListener('blur', () => { if (el('#hfuRepo').value.trim()) { hf.repoTouched = true; renderRepoError(); } });
    el('#hfuBase').addEventListener('input', renderBaseError);
    el('#hfuPlan').addEventListener('click', (event) => {
      const button = event.target.closest('button[data-hfu-action]');
      if (!button || button.disabled) return;
      if (button.dataset.hfuAction === 'back') backToForm();
      else if (button.dataset.hfuAction === 'confirm') confirmStart();
    });
    el('#hfuCancelButton').addEventListener('click', cancelUpload);
    el('#hfuRetryButton').addEventListener('click', openAgain);
    el('#hfuAnotherButton').addEventListener('click', (event) => open({}, event.currentTarget));
    // The stored models are drawn by app.js; their buttons are handled here.
    document.addEventListener('click', (event) => {
      const button = event.target.closest('button[data-hfu-output]');
      if (!button || button.disabled) return;
      open({ name: button.dataset.hfuOutput }, button);
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) stopPolling();
      else if (pageOpen()) refreshTask().then(schedulePoll);
    });
    renderSourceOptions();
    renderStep();
    // An upload still running after a reload marks its output at once.
    refreshTask();
  }

  return { init, viewChanged, render, decorateLibrary, outputBusy, open, outputRenamed };
})();
