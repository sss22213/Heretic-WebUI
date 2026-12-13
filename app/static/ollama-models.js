// The Ollama model manager on the "模型與 Ollama" page: every model the Ollama
// server at the page's address holds, which are loaded, details on demand,
// rename and delete. Loaded before app.js, which calls ollamaModels.init() once,
// configure() with /api/system, refresh() when the page opens, render() when
// the language changes and noteImport() with every poll of the Ollama import.
//
// The server gives each call a hard deadline and answers "not reachable" when
// it passes; the browser has a deadline of its own, a little longer, so the
// panel never stays on "loading". Nothing polls: the list loads when the page
// opens, on the refresh button, after a rename or a delete and when an import
// finishes.
//
// A rename is a copy to the new name and the removal of the old one, both done
// by the server (POST /api/ollama/manager/model/rename); Ollama has no rename.
//
// Everything Ollama sends (names, templates, licenses) is untrusted text and
// goes through esc() or textContent; attributes carry list indices, not names.
//
// Each row can also be pushed to ollama.com (POST /api/ollama/push): the push
// is a background task of the server's, one at a time, run by the Ollama
// server itself. Its card above the list follows GET /api/ollama/push, polled
// every second while the push is active and every ten seconds otherwise, only
// while the page is open and the tab visible (app.js calls openPage() and
// leavePage()); the task comes from the server, so a reload shows it again.

const ollamaModels = (() => {
  // Seconds the browser waits past the server's deadline for its answer.
  const BROWSER_MARGIN = 4;
  const panel = {
    phase: 'idle', data: null, problem: null, address: '', defaultAddress: '',
    request: 0, controller: null, timeouts: { list: 5, show: 8, delete: 30, rename: 30 },
    details: new Map(), lastImport: null,
    pendingDelete: null, deleting: false, returnFocus: null,
    // The rename dialog's model (name and server, as it was opened), and a
    // rename that did not fully finish, shown above the list until dismissed.
    pendingRename: null, renaming: false, notice: null,
  };
  // The push to ollama.com: the server's current or last task, the stored
  // namespace, the open form (one at a time, drawn from here like the details)
  // and the action under way ('cancel', 'retry' or 'remove').
  const push = {
    task: null, namespace: null, loaded: false, error: null, timer: 0, request: 0, accountRequest: 0,
    form: null, busy: '', actionError: null, shape: '',
  };
  const el = (selector) => document.querySelector(selector);
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (character) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[character]));
  const number = (value) => new Intl.NumberFormat(state.locale).format(value);
  // formatTime throws on a date it cannot read; Ollama's text is shown as it is then.
  const when = (value) => { try { return formatTime(value); } catch (_) { return String(value); } };
  const pageOpen = () => el('#ollamaView')?.classList.contains('active');
  const typedAddress = () => (el('#ollamaBaseUrl')?.value || '').trim();

  // fetch with a deadline of its own; never throws. `body` is sent as JSON.
  async function request(path, { method = 'GET', seconds, signal, body } = {}) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), seconds * 1000);
    const forward = () => controller.abort();
    signal?.addEventListener('abort', forward);
    const headers = { Accept: 'application/json' };
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    try {
      const response = await fetch(path, {
        method, signal: controller.signal, headers, body: body === undefined ? undefined : JSON.stringify(body),
      });
      const data = await response.json().catch(() => ({}));
      return { ok: response.ok, status: response.status, data };
    } catch (error) {
      if (signal?.aborted) return { superseded: true };
      if (controller.signal.aborted) return { browserTimeout: true, seconds };
      return { offline: true, message: error?.message || String(error) };
    } finally {
      window.clearTimeout(timer);
      signal?.removeEventListener('abort', forward);
    }
  }

  const query = (values) => {
    const params = new URLSearchParams();
    Object.entries(values).forEach(([key, value]) => { if (value) params.set(key, value); });
    const text = params.toString();
    return text ? `?${text}` : '';
  };

  // What went wrong, in the page's language; the server's own words follow as detail.
  function reasonText(problem) {
    if (problem.reason === 'browser') return t('omReasonBrowser', { seconds: problem.seconds });
    if (problem.reason === 'timeout') {
      const phase = problem.phase ? t(`omPhase_${problem.phase}`) : '';
      return t('omReasonTimeout', { seconds: problem.timeout ?? panel.timeouts.list, phase });
    }
    const key = `omReason_${problem.reason}`;
    const text = t(key);
    return text === key ? (problem.message || problem.reason) : text;
  }

  // A response that is not a model list: the panel's error states. `state` is
  // the panel's; `phase` is the server's (where a connection stopped).
  function problemFrom(result, kind) {
    if (result.browserTimeout) return { state: 'unreachable', reason: 'browser', seconds: result.seconds };
    if (result.offline) return { state: 'error', message: t('omWebuiOffline'), error: result.message };
    const data = result.data || {};
    if (!result.ok) {
      const detail = Array.isArray(data.detail) ? data.detail.map((item) => item.msg).join(', ') : data.detail;
      // The WebUI refused the typed address itself: no Ollama was asked, so
      // this is not "Ollama answered with an error".
      if (kind === 'list' && [400, 422].includes(result.status)) return { state: 'unreachable', reason: 'address', error: detail || `HTTP ${result.status}` };
      return { state: 'error', message: detail || `HTTP ${result.status}`, http: result.status };
    }
    if (data.status === 'unreachable') return { ...data, state: 'unreachable' };
    if (data.status === 'error') return { ...data, state: 'error', http: data.http_status };
    if (kind === 'list' && !Array.isArray(data.models)) return { state: 'error', message: t('omBadAnswer') };
    return null;
  }

  async function refresh() {
    panel.controller?.abort();
    const controller = new AbortController();
    panel.controller = controller;
    const id = ++panel.request;
    const address = typedAddress();
    panel.address = address || panel.defaultAddress;
    // Another server's list must not stand in for this one's while it loads.
    if (panel.data && panel.data.base_url !== panel.address.replace(/\/+$/, '')) {
      panel.data = null;
      panel.details.clear();
    }
    panel.phase = 'loading';
    render();
    const result = await request(`/api/ollama/manager/models${query({ base_url: address })}`, {
      seconds: panel.timeouts.list + BROWSER_MARGIN, signal: controller.signal,
    });
    if (id !== panel.request || result.superseded) return;
    panel.controller = null;
    const problem = problemFrom(result, 'list');
    panel.details.clear();
    if (problem) {
      panel.phase = problem.state; panel.problem = problem; panel.data = null;
      if (problem.base_url) panel.address = problem.base_url;
    } else {
      panel.phase = 'ok'; panel.problem = null; panel.data = result.data;
      panel.address = result.data.base_url || panel.address;
      if (result.data.timeout) panel.timeouts.list = result.data.timeout;
    }
    render();
  }

  function renderSummary(data) {
    const parts = [
      data.version ? `<span>Ollama <strong>${esc(data.version)}</strong></span>` : `<span>${esc(t('omVersionUnknown'))}</span>`,
      `<span>${esc(t('omModelCount', { count: number(data.count) }))}</span>`,
      `<span>${esc(t('omTotalSize', { size: formatBytes(data.total_size) }))}</span>`,
      data.loaded_known
        ? `<span>${esc(t('omLoadedCount', { count: number(data.loaded_count), vram: formatBytes(data.vram_total) }))}</span>`
        : '',
      `<span class="ollama-address" title="${esc(panel.address)}">${esc(panel.address)}</span>`,
    ];
    const warnings = (data.warnings || []).length
      ? `<p class="ollama-warning">${esc(t('omPartial'))} ${esc(data.warnings.join('；'))}</p>` : '';
    return `<div class="ollama-summary">${parts.join('')}</div>${warnings}`;
  }

  function renderProblem(problem) {
    const unreachable = problem.state === 'unreachable';
    const reason = unreachable ? reasonText(problem) : (problem.message || '');
    const technical = problem.error && !String(problem.message || '').includes(problem.error) ? problem.error : '';
    return `
      <div class="ollama-state ${unreachable ? 'unreachable' : 'error'}">
        <h3>${esc(t(unreachable ? 'omUnreachableTitle' : 'omErrorTitle'))}</h3>
        <p>${esc(t('omTriedAddress'))} <code>${esc(panel.address || '—')}</code></p>
        <p>${esc(t('omReason'))} ${esc(reason)}${problem.http && !reason.includes(`HTTP ${problem.http}`) ? ` <code>HTTP ${esc(problem.http)}</code>` : ''}</p>
        ${technical ? `<p class="ollama-technical"><code>${esc(technical)}</code></p>` : ''}
        <p class="ollama-hint">${esc(t(unreachable ? 'omUnreachableHint' : 'omErrorHint'))}</p>
        <button type="button" class="secondary" data-om-retry>${esc(t('omRetry'))}</button>
      </div>`;
  }

  function modelMeta(model) {
    return [
      model.size !== null && model.size !== undefined ? formatBytes(model.size) : null,
      model.parameter_size,
      model.quantization_level,
      model.family,
      model.modified_at ? when(model.modified_at) : null,
    ].filter(Boolean).map(esc).join(' · ');
  }

  function renderModel(model, index) {
    const open = panel.details.get(index)?.open;
    // The server marks what its tasks use; the active push is marked here too,
    // so its models show as in use without waiting for the list to reload.
    const inUse = model.in_use || pushUse(model.name);
    const pushing = push.task?.active ? push.task : null;
    const formOpen = push.form?.name === model.name;
    const badges = [
      model.loaded ? `<span class="status-badge loaded" title="${esc(model.expires_at ? t('omLoadedUntil', { time: when(model.expires_at) }) : '')}">${esc(t('omLoaded'))}${model.size_vram ? ` · ${esc(formatBytes(model.size_vram))}` : ''}</span>` : '',
      inUse ? `<span class="status-badge running" title="${esc(inUse)}">${esc(t('omInUse'))}</span>` : '',
    ].join('');
    const deleteLabel = inUse || t('omDeleteModel', { name: model.name });
    const renameTitle = inUse || t('omRenameModel', { name: model.name });
    const pushTitle = inUse || (pushing ? t('opBusyTitle', { target: pushing.target }) : t('opPushTitle', { name: model.name }));
    return `
      <article class="ollama-model" data-om-model="${index}">
        <div class="ollama-model-main">
          <div class="model-icon" aria-hidden="true">◇</div>
          <div class="model-copy">
            <div class="ollama-model-title"><strong title="${esc(model.name)}">${esc(model.name)}</strong>${badges}</div>
            <small>${modelMeta(model)}</small>
          </div>
          <div class="ollama-model-actions">
            <button type="button" class="secondary" data-om-toggle="${index}" data-om-key="toggle-${index}" aria-expanded="${open ? 'true' : 'false'}" aria-controls="ollamaModelDetails${index}">${esc(t(open ? 'omHideDetails' : 'omShowDetails'))}</button>
            <button type="button" class="secondary" data-op-open="${index}" data-om-key="push-${index}" aria-expanded="${formOpen ? 'true' : 'false'}" aria-controls="ollamaPushForm${index}" ${inUse || pushing ? 'disabled' : ''} title="${esc(pushTitle)}" aria-label="${esc(t('opPushTitle', { name: model.name }))}">${esc(t('opPushButton'))}</button>
            <button type="button" class="secondary" data-om-rename="${index}" data-om-key="rename-${index}" ${inUse ? 'disabled' : ''} title="${esc(renameTitle)}" aria-label="${esc(t('omRenameModel', { name: model.name }))}">${esc(t('omRenameButton'))}</button>
            <button type="button" class="model-delete" data-om-delete="${index}" data-om-key="delete-${index}" ${inUse ? 'disabled' : ''} title="${esc(deleteLabel)}" aria-label="${esc(deleteLabel)}">×</button>
          </div>
        </div>
        <div class="ollama-model-details" id="ollamaModelDetails${index}" ${open ? '' : 'hidden'}>${open ? renderDetails(index) : ''}</div>
        <div class="ollama-push-form-region" id="ollamaPushForm${index}" ${formOpen ? '' : 'hidden'}>${formOpen ? pushFormHtml(index) : ''}</div>
      </article>`;
  }

  function render() {
    const status = el('#ollamaManagerStatus');
    const list = el('#ollamaManagerList');
    if (!status || !list) return;
    // Re-rendering replaces the buttons; keep the keyboard where it was (and
    // the caret, in the push form's name field).
    const focused = document.activeElement;
    const focusKey = focused?.dataset?.omKey;
    const caret = focusKey && typeof focused.selectionStart === 'number' ? [focused.selectionStart, focused.selectionEnd] : null;
    const data = panel.data;
    // A push form of a model no longer in the list closes.
    if (push.form && panel.phase === 'ok' && !data.models.some((model) => model.name === push.form.name)) push.form = null;
    el('#ollamaManagerCount').textContent = panel.phase === 'ok' ? number(data.count) : '—';
    list.setAttribute('aria-busy', panel.phase === 'loading' ? 'true' : 'false');
    if (panel.phase === 'idle') {
      status.innerHTML = ''; list.innerHTML = '';
    } else if (panel.phase === 'loading') {
      status.innerHTML = `<div class="ollama-state loading"><span class="ollama-spinner" aria-hidden="true"></span><span>${esc(t('omLoading', { address: panel.address || '—', seconds: panel.timeouts.list }))}</span></div>`;
      // The same server's list stays, dimmed, until the answer replaces it
      // (drawn again from it, so a push form opened or closed meanwhile shows).
      if (!panel.data) list.innerHTML = '';
      else if (panel.data.models.length) list.innerHTML = panel.data.models.map(renderModel).join('');
    } else if (panel.phase === 'ok') {
      status.innerHTML = renderSummary(data);
      list.innerHTML = data.models.length
        ? data.models.map(renderModel).join('')
        : `<div class="empty-state">${esc(t('omEmpty'))}</div>`;
    } else {
      status.innerHTML = renderProblem(panel.problem);
      list.innerHTML = '';
    }
    if (focusKey) {
      const target = list.querySelector(`[data-om-key="${focusKey}"]`);
      target?.focus();
      if (caret && target?.setSelectionRange) target.setSelectionRange(caret[0], caret[1]);
    }
    updateForm();
    renderPush();
    renderNotice();
    // An open rename dialog checks its name against the list just drawn.
    updateRename();
  }

  function renderDetails(index) {
    const entry = panel.details.get(index);
    if (!entry || entry.phase === 'loading') {
      return `<p class="ollama-details-note"><span class="ollama-spinner" aria-hidden="true"></span>${esc(t('omDetailsLoading'))}</p>`;
    }
    if (entry.phase !== 'ok') {
      const problem = entry.problem;
      const reason = problem.state === 'unreachable' ? `${t('omUnreachableTitle')}：${reasonText(problem)}` : (problem.message || '');
      return `<p class="ollama-details-note">${esc(t('omDetailsFailed'))} ${esc(reason)}</p>
        <button type="button" class="secondary" data-om-details-retry="${index}" data-om-key="details-retry-${index}">${esc(t('omRetry'))}</button>`;
    }
    const info = entry.data;
    const model = panel.data.models[index];
    const context = info.context_length
      ? number(info.context_length) + (info.serving_context_length && info.serving_context_length !== info.context_length
        ? ` (${t('omServingContext', { count: number(info.serving_context_length) })})` : '')
      : null;
    const facts = [
      ['omArchitecture', info.architecture],
      ['omParameters', info.parameter_count ? `${info.parameter_size || ''} (${number(info.parameter_count)})`.trim() : info.parameter_size],
      ['omContext', context],
      ['omCapabilities', (info.capabilities || []).join(', ')],
      ['omQuantization', info.quantization_level],
      ['omFormat', info.format],
      ['omFamily', (info.families || []).length ? info.families.join(', ') : info.family],
      ['omParent', info.parent_model],
      ['omBaseModels', (info.base_models || []).join(', ') || info.basename],
      ['omDigest', model?.short_digest],
      ['omModified', info.modified_at ? when(info.modified_at) : null],
      ['omVram', model?.loaded ? `${formatBytes(model.size_vram)}${model.expires_at ? ` · ${t('omLoadedUntil', { time: when(model.expires_at) })}` : ''}` : null],
      ['omRenderer', [info.renderer, info.parser].filter(Boolean).join(' / ')],
    ].filter(([, value]) => value !== null && value !== undefined && value !== '');
    const texts = ['parameters', 'system', 'template', 'license'].map((name) => {
      const text = info.texts?.[name];
      if (!text) return '';
      const note = text.truncated ? ` <small>${esc(t('omTruncated', { shown: number(text.text.length), total: number(text.length) }))}</small>` : '';
      return `<details class="ollama-text"><summary>${esc(t(`omText_${name}`))}${note}</summary><pre>${esc(text.text)}</pre></details>`;
    }).join('');
    return `<dl class="ollama-facts">${facts.map(([key, value]) => `<div><dt>${esc(t(key))}</dt><dd>${esc(value)}</dd></div>`).join('')}</dl>${texts || `<p class="ollama-details-note">${esc(t('omNoTexts'))}</p>`}`;
  }

  function updateDetails(index) {
    const region = el(`#ollamaModelDetails${index}`);
    if (!region) return;
    const focusKey = document.activeElement?.dataset?.omKey;
    const open = panel.details.get(index)?.open;
    region.hidden = !open;
    region.innerHTML = open ? renderDetails(index) : '';
    const toggle = el(`[data-om-toggle="${index}"]`);
    if (toggle) {
      toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
      toggle.textContent = t(open ? 'omHideDetails' : 'omShowDetails');
    }
    if (focusKey) region.querySelector(`[data-om-key="${focusKey}"]`)?.focus();
  }

  async function loadDetails(index) {
    const model = panel.data?.models[index];
    if (!model) return;
    const listRequest = panel.request;
    const entry = { open: true, phase: 'loading' };
    panel.details.set(index, entry);
    updateDetails(index);
    // The server the list came from, whatever the field says by now.
    const result = await request(`/api/ollama/manager/model${query({ name: model.name, base_url: panel.data.base_url })}`, {
      seconds: panel.timeouts.show + BROWSER_MARGIN,
    });
    // A list loaded meanwhile renumbers the models.
    if (listRequest !== panel.request || panel.details.get(index) !== entry) return;
    const problem = problemFrom(result, 'show');
    if (problem) { entry.phase = 'failed'; entry.problem = problem; } else { entry.phase = 'ok'; entry.data = result.data; }
    if (entry.open) updateDetails(index);
  }

  function toggleDetails(index) {
    const entry = panel.details.get(index);
    if (entry?.open) { entry.open = false; updateDetails(index); return; }
    if (entry?.phase === 'ok') { entry.open = true; updateDetails(index); return; }
    if (entry?.phase === 'loading') { entry.open = true; updateDetails(index); return; }
    loadDetails(index);
  }

  // --- delete ---------------------------------------------------------------

  function openDelete(index, trigger) {
    const model = panel.data?.models[index];
    if (!model || model.in_use || pushUse(model.name)) return;
    // Deleted from the server the list came from, which the dialog names.
    panel.pendingDelete = { name: model.name, size: model.size, address: panel.data.base_url || panel.address };
    panel.returnFocus = trigger;
    el('#ollamaDeleteName').textContent = model.name;
    el('#ollamaDeleteDescription').textContent = t('omDeleteDescription', { address: panel.pendingDelete.address });
    el('#ollamaDeleteSize').textContent = t('omDeleteSize', { size: formatBytes(model.size) });
    el('#ollamaDeleteError').hidden = true;
    el('#ollamaDeleteError').textContent = '';
    setDeleting(false);
    el('#ollamaDeleteModal').hidden = false;
    el('#ollamaDeleteCancel').focus();
  }

  function closeDelete() {
    if (panel.deleting) return;
    panel.pendingDelete = null;
    el('#ollamaDeleteModal').hidden = true;
    const target = panel.returnFocus && document.body.contains(panel.returnFocus) ? panel.returnFocus : el('#ollamaManagerRefresh');
    panel.returnFocus = null;
    target?.focus();
  }

  function setDeleting(deleting) {
    panel.deleting = deleting;
    el('#ollamaDeleteConfirm').disabled = deleting;
    el('#ollamaDeleteCancel').disabled = deleting;
    el('#ollamaDeleteConfirm').textContent = t(deleting ? 'omDeleting' : 'omDeleteConfirm');
  }

  async function confirmDelete() {
    const pending = panel.pendingDelete;
    if (!pending || panel.deleting) return;
    setDeleting(true);
    const result = await request(`/api/ollama/manager/model${query({ name: pending.name, base_url: pending.address })}`, {
      method: 'DELETE', seconds: panel.timeouts.delete + BROWSER_MARGIN,
    });
    setDeleting(false);
    if (result.ok && result.data?.status === 'ok') {
      // The row it was opened from is gone: the keyboard goes to the refresh button.
      panel.returnFocus = null;
      closeDelete();
      toast(t('omDeleted', { name: pending.name, size: formatBytes(result.data.size ?? pending.size) }));
      refresh();
      return;
    }
    let message;
    if (result.browserTimeout) message = t('omDeleteBrowserTimeout', { seconds: result.seconds });
    else if (result.offline) message = t('omWebuiOffline');
    else message = result.data?.detail || `HTTP ${result.status}`;
    const error = el('#ollamaDeleteError');
    error.textContent = message;
    error.hidden = false;
    el('#ollamaDeleteCancel').focus();
    // The list may no longer be what the dialog was opened from.
    if (result.browserTimeout || [404, 504].includes(result.status)) refresh();
  }

  // Tab stays inside the open dialog: the backdrop the listener is on.
  function trapFocus(event) {
    const modal = event.currentTarget;
    if (event.key !== 'Tab' || modal.hidden) return;
    const controls = [...modal.querySelectorAll('button:not([disabled]), input:not([disabled])')];
    if (!controls.length) { event.preventDefault(); return; }
    const first = controls[0]; const last = controls[controls.length - 1];
    if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
    else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
  }

  // --- rename ---------------------------------------------------------------

  // What is wrong with a new name, as [key, variables]; null when nothing is.
  // The name rules the server checks: at most three "/"-separated parts and a
  // tag after ":", each at most 80 characters of letters, digits, "_", "-" and
  // ".", not starting with "." or "-"; and no model it would land on.
  function renameProblem(text, pending) {
    const value = String(text || '').trim();
    if (!value) return ['omRenameEmpty'];
    const pieces = value.split('/');
    if (pieces.length > 3) return ['omRenameSlashes', { count: number(pieces.length) }];
    const last = pieces.pop();
    const colon = last.indexOf(':');
    const segments = colon < 0 ? [...pieces, last] : [...pieces, last.slice(0, colon), last.slice(colon + 1)];
    if (segments.some((segment) => !segment)) return ['omRenamePartEmpty'];
    const long = segments.find((segment) => segment.length > SEGMENT_LIMIT);
    if (long) return ['omRenamePartLong', { value: long, count: number(long.length), limit: SEGMENT_LIMIT }];
    const wrong = segments.find((segment) => !PART_PATTERN.test(segment));
    if (wrong) return ['omRenameChars', { value: wrong }];
    const own = canonicalName(value);
    if (own === canonicalName(pending.name)) return ['omRenameSame'];
    // Only the list of the server the dialog renames on says what is taken.
    const models = panel.data && (panel.data.base_url || panel.address) === pending.address ? panel.data.models : [];
    const taken = models.find((model) => canonicalName(model.name) === own);
    if (taken) return ['omRenameTaken', { name: taken.name }];
    return null;
  }

  function openRename(index, trigger) {
    const model = panel.data?.models[index];
    if (!model || model.in_use || pushUse(model.name)) return;
    // Renamed on the server the list came from, which the dialog names.
    panel.pendingRename = { name: model.name, address: panel.data.base_url || panel.address, refusal: null, error: null };
    panel.returnFocus = trigger;
    el('#ollamaRenameName').textContent = model.name;
    const input = el('#ollamaRenameInput');
    input.value = model.name;
    panel.renaming = false;
    updateRename();
    el('#ollamaRenameModal').hidden = false;
    // Selected, so typing replaces the name and the arrow keys edit it.
    input.focus();
    input.select();
  }

  // The dialog's changing parts: the check of the typed name, the server's
  // answer and the buttons. Called while typing, after each answer and with
  // every render (a new list or language).
  function updateRename() {
    const pending = panel.pendingRename;
    if (!pending) return;
    const input = el('#ollamaRenameInput');
    const value = input.value.trim();
    setText(el('#ollamaRenameDescription'), t('omRenameDescription', { address: pending.address }));
    // A refusal of the server's belongs to the name it was for.
    const refusal = pending.refusal && pending.refusal.value === value ? pending.refusal : null;
    const problem = renameProblem(value, pending);
    const text = refusal ? refusal.text : (problem ? t(problem[0], problem[1]) : '');
    // The untouched current name is a note, not a mistake.
    const invalid = Boolean(refusal) || Boolean(problem && problem[0] !== 'omRenameSame');
    const problemNode = el('#ollamaRenameProblem');
    problemNode.hidden = !text;
    problemNode.className = invalid ? 'field-warning' : 'field-note';
    setText(problemNode, text);
    input.setAttribute('aria-invalid', invalid ? 'true' : 'false');
    const latest = !text && !value.split('/').pop().includes(':');
    const hint = el('#ollamaRenameHint');
    hint.hidden = !latest;
    setText(hint, latest ? t('omRenameLatest', { name: withTag(value) }) : '');
    const error = el('#ollamaRenameError');
    error.hidden = !pending.error;
    setText(error, pending.error || '');
    input.disabled = panel.renaming;
    el('#ollamaRenameCancel').disabled = panel.renaming;
    const confirm = el('#ollamaRenameConfirm');
    confirm.disabled = panel.renaming || Boolean(problem) || Boolean(refusal?.blocking);
    setText(confirm, t(panel.renaming ? 'omRenaming' : 'omRenameConfirm'));
  }

  function closeRename() {
    if (panel.renaming) return;
    const name = panel.pendingRename?.name;
    panel.pendingRename = null;
    el('#ollamaRenameModal').hidden = true;
    // The button it was opened from, or the same model's once the list was drawn again.
    let target = panel.returnFocus && document.body.contains(panel.returnFocus) ? panel.returnFocus : null;
    if (!target) {
      const index = (panel.data?.models || []).findIndex((model) => model.name === name);
      if (index >= 0) target = el(`[data-om-rename="${index}"]`);
    }
    if (!target || target.disabled) target = el('#ollamaManagerRefresh');
    panel.returnFocus = null;
    target?.focus();
  }

  // After the list reloads, the keyboard goes to the rename button of the
  // first of `names` it holds, unless it has moved on outside the list.
  function focusModel(names) {
    const active = document.activeElement;
    if (active && active !== document.body && !el('#ollamaManagerList').contains(active)) return;
    const models = panel.data?.models || [];
    for (const name of names) {
      const index = models.findIndex((model) => canonicalName(model.name) === canonicalName(name));
      if (index < 0) continue;
      const button = el(`[data-om-rename="${index}"]`);
      (button && !button.disabled ? button : el(`[data-om-toggle="${index}"]`))?.focus();
      return;
    }
  }

  async function confirmRename() {
    const pending = panel.pendingRename;
    if (!pending || panel.renaming) return;
    const input = el('#ollamaRenameInput');
    const value = input.value.trim();
    const refused = pending.refusal?.blocking && pending.refusal.value === value;
    if (renameProblem(value, pending) || refused) { input.focus(); return; }
    pending.refusal = null;
    pending.error = null;
    panel.renaming = true;
    updateRename();
    // Every control is disabled meanwhile; the dialog keeps the keyboard.
    el('#ollamaRenameDialog').focus();
    const result = await request('/api/ollama/manager/model/rename', {
      method: 'POST', body: { name: pending.name, new_name: value, base_url: pending.address },
      seconds: panel.timeouts.rename + BROWSER_MARGIN,
    });
    panel.renaming = false;
    const status = result.data?.status;
    if (result.ok && status === 'ok') {
      const renamed = result.data.new_name || value;
      // The old name's push form has nothing left to push.
      if (push.form?.name === pending.name) { push.form = null; push.accountRequest += 1; }
      closeRename();
      toast(t('omRenamed', { from: pending.name, to: renamed }));
      await refresh();
      focusModel([renamed]);
      return;
    }
    if (status === 'partial' || status === 'unknown') {
      // Both names, or only the old one, may be there now: the list shows
      // which, and the server's account stays above it until dismissed.
      panel.notice = { kind: status, from: pending.name, to: result.data.new_name || value, detail: refusalText(result) };
      closeRename();
      renderNotice();
      await refresh();
      focusModel([pending.name, value]);
      return;
    }
    if (['exists', 'in_use'].includes(status) || [400, 422].includes(result.status)) {
      // A taken or refused name stays refused until it is changed; a model in
      // use may be free again in a moment.
      pending.refusal = { value, text: refusalText(result), blocking: status !== 'in_use' };
      updateRename();
      input.focus();
      // The list may not have shown the name that is taken.
      if (status === 'exists') refresh();
      return;
    }
    if (result.browserTimeout) pending.error = t('omRenameBrowserTimeout', { seconds: result.seconds });
    else if (result.ok) pending.error = t('omBadAnswer');
    else pending.error = refusalText(result);
    updateRename();
    // Ollama refused or was not reached: nothing changed, and trying again may work.
    const retry = !result.browserTimeout && status !== 'not_found';
    el(retry ? '#ollamaRenameConfirm' : '#ollamaRenameCancel').focus();
    // The list may no longer be what the dialog was opened from.
    if (result.browserTimeout || status === 'not_found') refresh();
  }

  function renderNotice() {
    const node = el('#ollamaManagerNotice');
    if (!node) return;
    const notice = panel.notice;
    node.hidden = !notice;
    setHtml(node, notice ? `
      <div class="ollama-state error">
        <h3>${esc(t(notice.kind === 'partial' ? 'omRenamePartialTitle' : 'omRenameUnknownTitle'))}</h3>
        <p class="ollama-notice-names"><code>${esc(notice.from)}</code><span class="ollama-push-arrow" aria-hidden="true">→</span><span class="sr-only">${esc(t('omRenameNoticeArrow'))}</span><code>${esc(notice.to)}</code></p>
        <p class="ollama-push-multiline">${esc(notice.detail)}</p>
        <p class="ollama-hint">${esc(t('omRenameNoticeHint'))}</p>
        <button type="button" class="secondary" data-om-notice-dismiss>${esc(t('omRenameNoticeDismiss'))}</button>
      </div>` : '');
  }

  function dismissNotice() {
    panel.notice = null;
    renderNotice();
    el('#ollamaManagerRefresh').focus();
  }

  // --- push to ollama.com ---------------------------------------------------

  const PUSH_POLL = { active: 1000, idle: 10000 };
  // Seconds the browser waits: the account check is one /api/me within the
  // server's 15 s, the copy's removal one list and one delete within its 30 s;
  // the other calls answer at once.
  const PUSH_SECONDS = { status: 10, account: 15 + BROWSER_MARGIN, start: 15, cancel: 10, removeCopy: 60 };
  const PUSH_PLACEHOLDER = 'your-name/model:tag';
  // The hub name rules the server checks (Ollama's types/model/name.go and the
  // import form's 80-character segments), so obvious mistakes show while typing.
  const NAMESPACE_PATTERN = /^[A-Za-z0-9_][A-Za-z0-9_-]*$/;
  const PART_PATTERN = /^[A-Za-z0-9_][A-Za-z0-9_.-]*$/;
  const SEGMENT_LIMIT = 80;

  // A model name as Ollama compares it (canonical_model_name in app/ollama_models.py).
  function canonicalName(name) {
    let value = String(name || '').trim().toLowerCase().replace(/^registry\.ollama\.ai\//, '');
    if (value.startsWith('library/') && !value.slice(8).includes('/')) value = value.slice(8);
    if (!value.split('/').pop().includes(':')) value += ':latest';
    return value;
  }

  // Why a model is in use by the active push, as the server words it; null when it is not.
  function pushUse(name) {
    const task = push.task;
    if (!task?.active) return null;
    const own = canonicalName(name);
    return [task.source, task.target].some((item) => canonicalName(item) === own)
      ? t('opInUseReason', { source: task.source, target: task.target }) : null;
  }

  const namespaceOf = (text) => {
    const value = String(text || '').trim();
    return value.includes('/') ? value.split('/')[0] : '';
  };
  const withTag = (text) => {
    const value = String(text || '').trim();
    return value.split('/').pop().includes(':') ? value : `${value}:latest`;
  };
  // The model's own name and tag under a namespace: hf.co/org/repo:Q4_K_M becomes <namespace>/repo:Q4_K_M.
  const defaultTarget = (source, namespace) => {
    const own = String(source).split('/').pop();
    return namespace ? `${namespace}/${own}` : own;
  };

  // What is wrong with a hub name, as [key, variables]; null when nothing is.
  function targetProblem(text) {
    const value = String(text || '').trim();
    if (!value) return ['opNameEmpty'];
    if (value.length > 250) return ['opNameTooLong', { count: number(value.length) }];
    const pieces = value.split('/');
    if (pieces.length > 2) return ['opNameSlashes'];
    if (pieces.length === 1 || !pieces[0]) return ['opNameNoNamespace'];
    const [namespace, rest] = pieces;
    if (/[.:]/.test(namespace)) return ['opNameNamespaceHost'];
    const colon = rest.indexOf(':');
    const model = colon < 0 ? rest : rest.slice(0, colon);
    const tag = colon < 0 ? null : rest.slice(colon + 1);
    const segments = [['namespace', namespace], ['model', model]].concat(tag === null ? [] : [['tag', tag]]);
    for (const [part, segment] of segments) {
      if (!segment) return part === 'tag' ? ['opNameTagEmpty'] : ['opNamePartEmpty', { part: t(`opPart_${part}`) }];
      if (segment.length > SEGMENT_LIMIT) {
        return ['opNamePartLong', { part: t(`opPart_${part}`), value: segment, count: number(segment.length), limit: SEGMENT_LIMIT }];
      }
    }
    if (!NAMESPACE_PATTERN.test(namespace)) return ['opNameNamespaceChars'];
    if (namespace.toLowerCase() === 'library') return ['opNameLibrary'];
    if (!PART_PATTERN.test(model)) return ['opNameModelChars'];
    if (tag !== null && tag.includes(':')) return ['opNameColons'];
    if (tag !== null && !PART_PATTERN.test(tag)) return ['opNameTagChars'];
    return null;
  }

  // A refused or failed call in words: the server's own (zh-TW) detail, or what the browser saw.
  function refusalText(result) {
    if (result.browserTimeout) return t('omReasonBrowser', { seconds: result.seconds });
    if (result.offline) return t('omWebuiOffline');
    const detail = result.data?.detail;
    if (Array.isArray(detail)) return detail.map((item) => item.msg).join(', ');
    return detail || `HTTP ${result.status}`;
  }

  // A link only to ollama.com over https; any other address the server relays stays text.
  function ollamaLink(url, label) {
    try {
      const parsed = new URL(url);
      if (parsed.protocol === 'https:' && (parsed.hostname === 'ollama.com' || parsed.hostname.endsWith('.ollama.com'))) {
        return `<a href="${esc(parsed.href)}" target="_blank" rel="noopener noreferrer">${esc(label || url)}</a>`;
      }
    } catch (_) { /* not an address */ }
    return `<code>${esc(url)}</code>`;
  }

  function durationText(seconds) {
    const value = Math.max(0, Number(seconds) || 0);
    const [amount, unit] = value < 90 ? [Math.round(value), 'second']
      : value < 5400 ? [Math.round(value / 60), 'minute'] : [Math.round(value / 360) / 10, 'hour'];
    try {
      return new Intl.NumberFormat(state.locale, { style: 'unit', unit, unitDisplay: 'long', maximumFractionDigits: 1 }).format(amount);
    } catch (_) { return `${amount} ${unit}`; }
  }

  // Unchanged text and markup are not rewritten, so a poll keeps a selection
  // or a button under the pointer.
  const setText = (node, text) => { if (node && node.textContent !== text) node.textContent = text; };
  const setHtml = (node, html) => { if (node && node.opHtml !== html) { node.innerHTML = html; node.opHtml = html; } };

  // The form under a model's row. Its parts that change while typing or with
  // the account check are filled by updateForm(), never the field itself.
  function pushFormHtml(index) {
    const form = push.form;
    const id = `ollamaPushTarget${index}`;
    return `
      <form class="ollama-push-form" data-op-form novalidate aria-labelledby="ollamaPushFormTitle${index}">
        <h3 id="ollamaPushFormTitle${index}">${esc(t('opTitle'))}</h3>
        <dl class="ollama-facts ollama-push-source">
          <div><dt>${esc(t('opSource'))}</dt><dd>${esc(form.name)}</dd></div>
          <div><dt>${esc(t('opServer'))}</dt><dd>${esc(form.address || '—')}</dd></div>
        </dl>
        <div class="field">
          <label for="${id}">${esc(t('opTargetLabel'))}</label>
          <input id="${id}" data-op-target data-om-key="push-target" value="${esc(form.value)}" placeholder="${esc(PUSH_PLACEHOLDER)}" autocomplete="off" autocapitalize="off" spellcheck="false" aria-describedby="${id}Help ${id}Problem">
          <small id="${id}Help">${esc(t('opTargetHelp'))}</small>
          <small class="field-warning" id="${id}Problem" data-op-problem hidden></small>
        </div>
        <p class="ollama-push-copy-note" data-op-copy-note hidden></p>
        <div class="ollama-push-account" data-op-account aria-live="polite"></div>
        <ul class="ollama-push-notes">${['opNoteSignin', 'opNoteLimit', 'opNoteHub'].map((key) => `<li>${esc(t(key))}</li>`).join('')}</ul>
        <p class="ollama-push-alert" data-op-busy hidden></p>
        <p class="ollama-push-alert" data-op-form-error role="alert" hidden></p>
        <div class="ollama-push-actions">
          <button type="button" class="secondary" data-op-close data-om-key="push-close">${esc(t('opClose'))}</button>
          <button type="submit" class="primary" data-op-start data-om-key="push-start">${esc(t('opStart'))}</button>
        </div>
      </form>`;
  }

  // The answer of GET /api/ollama/push/account, as the contract lists its kinds.
  function accountHtml(form) {
    const account = form.account;
    if (!account || account.phase === 'loading') {
      return `<p class="ollama-details-note"><span class="ollama-spinner" aria-hidden="true"></span>${esc(t('opAccountChecking'))}</p>`;
    }
    const result = account.result;
    const data = result.ok ? (result.data || {}) : {};
    const multiline = (text) => (text ? `<p class="ollama-push-multiline">${esc(text)}</p>` : '');
    const raw = (text) => (text ? `<div class="ollama-push-raw"><span>${esc(t('opRawText'))}</span><pre>${esc(text)}</pre></div>` : '');
    const hint = (key) => `<p class="ollama-push-hint">${esc(t(key))}</p>`;
    let tone = 'warn';
    let body;
    if (!result.ok) {
      body = `<p>${esc(t('opAccountFailed', { error: refusalText(result) }))}</p>`;
    } else if (data.status === 'signed_in') {
      const user = String(data.user || '');
      const namespace = namespaceOf(form.value);
      body = `<p>${esc(t('opAccountSignedIn', { user }))}${data.plan ? ` <small>(${esc(data.plan)})</small>` : ''}</p>`;
      if (namespace && user && namespace.toLowerCase() !== user.toLowerCase()) body += `<p>${esc(t('opAccountMismatch', { namespace, user }))}</p>`;
      else tone = 'ok';
    } else if (data.status === 'not_signed_in') {
      body = `<p><strong>${esc(t('opAccountNotSignedIn'))}</strong></p>${multiline(data.detail)}`
        + `${data.signin_url ? `<p>${ollamaLink(data.signin_url, t('opSigninLink'))}</p>` : ''}${raw(data.raw)}${hint('opAccountNotSignedInHint')}`;
    } else if (data.status === 'unreachable') {
      // The reason in the page's language, as the list states it; the technical error after it.
      const key = `omReason_${data.reason}`;
      const reason = t(key) === key ? (data.message || data.detail || data.reason || '') : t(key);
      body = `<p><strong>${esc(t('opAccountUnreachable'))}</strong></p><p>${esc(t('omReason'))} ${esc(reason)}</p>`
        + `${data.error && !reason.includes(data.error) ? `<p class="ollama-push-hint"><code>${esc(data.error)}</code></p>` : ''}${hint('opAccountUnreachableHint')}`;
    } else {
      body = `<p><strong>${esc(t('opAccountUnknown'))}</strong>${data.http_status ? ` <code>HTTP ${esc(data.http_status)}</code>` : ''}</p>`
        + `${multiline(data.detail)}${raw(data.raw)}${hint('opAccountUnknownHint')}`;
    }
    return `<div class="ollama-push-account-body ${tone}">${body}</div>`
      + `<button type="button" class="chart-button" data-op-recheck data-om-key="push-recheck">${esc(t('opRecheck'))}</button>`;
  }

  function updateForm() {
    const form = push.form;
    const node = el('[data-op-form]');
    if (!form || !node) return;
    const problem = targetProblem(form.value);
    const problemNode = node.querySelector('[data-op-problem]');
    problemNode.hidden = !problem;
    setText(problemNode, problem ? t(problem[0], problem[1]) : '');
    node.querySelector('[data-op-target]').setAttribute('aria-invalid', problem ? 'true' : 'false');
    const copyNote = node.querySelector('[data-op-copy-note]');
    copyNote.hidden = Boolean(problem);
    const same = canonicalName(form.value) === canonicalName(form.name);
    setText(copyNote, problem ? '' : (same ? t('opNoCopyNote') : t('opCopyNote', { target: withTag(form.value) })));
    setHtml(node.querySelector('[data-op-account]'), accountHtml(form));
    const active = push.task?.active ? push.task : null;
    const busy = node.querySelector('[data-op-busy]');
    busy.hidden = !active;
    setText(busy, active ? t('opFormBusy', { target: active.target }) : '');
    const error = node.querySelector('[data-op-form-error]');
    error.hidden = !form.error;
    setText(error, form.error || '');
    const start = node.querySelector('[data-op-start]');
    start.disabled = Boolean(problem) || form.starting || Boolean(active);
    setText(start, t(form.starting ? 'opStarting' : 'opStart'));
  }

  // `value` reopens the form with a name to correct (after a failed push).
  function openPushForm(index, value = null) {
    const model = panel.data?.models[index];
    if (!model) return;
    if (push.form?.name === model.name && value === null) { closePushForm(); return; }
    push.form = {
      name: model.name, address: panel.data.base_url || panel.address,
      value: value ?? defaultTarget(model.name, push.namespace), edited: value !== null,
      account: { phase: 'loading' }, error: null, starting: false,
    };
    render();
    const input = el('[data-op-target]');
    if (input) {
      // Without a namespace yet, the caret waits where it goes.
      const caret = namespaceOf(input.value) ? input.value.length : 0;
      input.focus();
      input.setSelectionRange(caret, caret);
      input.closest('.ollama-model')?.scrollIntoView({ block: 'nearest' });
    }
    checkAccount();
  }

  function closePushForm() {
    const name = push.form?.name;
    push.form = null;
    push.accountRequest += 1;
    render();
    const index = (panel.data?.models || []).findIndex((model) => model.name === name);
    if (index >= 0) el(`[data-op-open="${index}"]`)?.focus();
  }

  async function checkAccount() {
    const form = push.form;
    if (!form) return;
    const id = ++push.accountRequest;
    form.account = { phase: 'loading' };
    updateForm();
    const result = await request(`/api/ollama/push/account${query({ base_url: form.address })}`, { seconds: PUSH_SECONDS.account });
    if (id !== push.accountRequest || push.form !== form) return;
    form.account = { phase: 'done', result };
    // An empty namespace becomes the signed-in account's.
    const user = result.ok && result.data?.status === 'signed_in' ? String(result.data.user || '') : '';
    if (user && !namespaceOf(form.value)) {
      form.value = `${user}/${form.value.trim().replace(/^\/+/, '')}`;
      const input = el('[data-op-target]');
      if (input) input.value = form.value;
    }
    updateForm();
  }

  function noteTyping(input) {
    const form = push.form;
    if (!form) return;
    form.value = input.value;
    form.edited = true;
    form.error = null;
    updateForm();
  }

  async function startFromForm() {
    const form = push.form;
    if (!form || form.starting || push.task?.active) return;
    if (targetProblem(form.value)) { el('[data-op-target]')?.focus(); return; }
    form.starting = true;
    form.error = null;
    updateForm();
    const outcome = await startPush({
      source: form.name, target: form.value.trim(), base_url: form.address || null,
      replace_existing: false, ignore_namespace_mismatch: false,
    });
    form.starting = false;
    if (push.form !== form) return;
    if (outcome.ok) {
      push.form = null;
      render();
      showPushCard();
    } else {
      form.error = outcome.message;
      updateForm();
    }
  }

  // POST /api/ollama/push; the server's message when it refuses.
  async function startPush(body) {
    const result = await request('/api/ollama/push', { method: 'POST', body, seconds: PUSH_SECONDS.start });
    const task = result.ok ? result.data?.task : null;
    if (task) {
      // A poll sent before the start would bring back the task before it.
      push.request += 1;
      Object.assign(push, { task, loaded: true, error: null, actionError: null });
      if (task.namespace) push.namespace = task.namespace;
      renderPush();
      schedulePush();
      refresh();
      toast(t('opStarted', { target: task.target }));
      return { ok: true };
    }
    // Another push runs, or the answer did not come in time: show what the server has.
    if (result.browserTimeout || result.status === 409) loadPush().then(schedulePush);
    return { ok: false, message: refusalText(result) };
  }

  function showPushCard() {
    const card = el('#ollamaPush');
    if (!card || card.hidden) return;
    card.scrollIntoView({ block: 'nearest' });
    card.querySelector('#ollamaPushTitle')?.focus({ preventScroll: true });
  }

  async function cancelPush() {
    const task = push.task;
    if (!task?.active || task.status === 'cancelling' || push.busy) return;
    if (!window.confirm(t('opConfirmCancel', { target: task.target }))) return;
    push.busy = 'cancel';
    push.actionError = null;
    renderPush();
    const result = await request('/api/ollama/push/cancel', { method: 'POST', seconds: PUSH_SECONDS.cancel });
    push.busy = '';
    if (result.ok && result.data?.task) {
      push.request += 1;
      push.task = result.data.task;
      toast(t('opCancelSent'));
    } else if (result.status !== 409) {
      push.actionError = refusalText(result);
    }
    renderPush();
    // 409: it had ended meanwhile; the next answer shows how.
    if (!result.ok) loadPush().then(schedulePush);
    else schedulePush();
  }

  // The same push again. The flags the last request carried stay, since a
  // retry after target_exists can still end in namespace_mismatch.
  async function retryPush(action) {
    const task = push.task;
    if (!task || task.active || push.busy) return;
    if (action === 'replace' && !window.confirm(t('opConfirmReplace', { target: task.target, source: task.source }))) return;
    push.busy = 'retry';
    push.actionError = null;
    renderPush();
    const outcome = await startPush({
      source: task.source, target: task.target, base_url: task.base_url || null,
      replace_existing: Boolean(task.replace_existing) || action === 'replace',
      ignore_namespace_mismatch: Boolean(task.ignore_namespace_mismatch) || action === 'ignore',
    });
    push.busy = '';
    if (!outcome.ok) push.actionError = outcome.message;
    renderPush();
    if (outcome.ok) showPushCard();
  }

  function editTarget() {
    const task = push.task;
    if (!task) return;
    const index = (panel.data?.models || []).findIndex((model) => canonicalName(model.name) === canonicalName(task.source));
    if (index < 0) {
      push.actionError = t('opModelGone', { name: task.source });
      renderPush();
      return;
    }
    openPushForm(index, task.target);
  }

  async function removeCopy() {
    const task = push.task;
    if (!task?.copy_removable || push.busy) return;
    if (!window.confirm(t('opConfirmRemoveCopy', { target: task.target, source: task.source }))) return;
    push.busy = 'remove';
    push.actionError = null;
    renderPush();
    const result = await request('/api/ollama/push/remove-copy', { method: 'POST', seconds: PUSH_SECONDS.removeCopy });
    push.busy = '';
    if (result.ok && result.data?.status === 'ok') {
      if (result.data.task) { push.request += 1; push.task = result.data.task; }
      toast(t('opCopyRemovedToast', { name: result.data.removed || task.target }));
    } else {
      push.actionError = refusalText(result);
    }
    renderPush();
    // The list has one name fewer, or may not be what it showed any more.
    if (result.ok || result.browserTimeout || [404, 504].includes(result.status)) refresh();
    // A refusal changes what is offered (404: the copy is gone).
    if (!result.ok) loadPush();
  }

  async function copyCommand(button) {
    const code = button.parentElement?.querySelector('[data-op-command]');
    if (!code) return;
    // The clipboard API needs a secure page; otherwise the command is selected.
    try {
      await navigator.clipboard.writeText(code.textContent);
      toast(t('opCopied'));
    } catch (_) {
      window.getSelection().selectAllChildren(code);
      toast(t('opCopyFailed'));
    }
  }

  // The main action goes last, rightmost like the form's start button (on top on a phone).
  function retryHtml(task) {
    const kind = task.status === 'cancelled' ? 'cancelled' : task.error_kind;
    const disabled = push.busy ? ' disabled' : '';
    const button = (action, label, style = 'secondary') => `<button type="button" class="${style}" data-op-retry="${action}" data-op-key="retry-${action}"${disabled}>${esc(label)}</button>`;
    const edit = `<button type="button" class="secondary" data-op-edit data-op-key="edit"${disabled}>${esc(t('opEditName'))}</button>`;
    let note = '';
    let buttons;
    if (kind === 'target_exists') {
      note = t('opReplaceNote', { target: task.target, source: task.source });
      buttons = [edit, button('replace', t('opReplaceButton', { target: task.target }), 'danger')];
    } else if (kind === 'namespace_mismatch') {
      note = t('opMismatchNote', { namespace: task.namespace, user: task.signed_in_as || t('opUnknownUser') });
      buttons = [edit, button('ignore', t('opIgnoreButton', { namespace: task.namespace }))];
    } else if (kind === 'not_found') {
      buttons = [`<button type="button" class="secondary" data-om-retry data-op-key="refresh">${esc(t('opRefreshList'))}</button>`];
    } else if (kind === 'not_signed_in') {
      buttons = [edit, button('plain', t('opRetrySignedIn'))];
    } else {
      buttons = [edit, button('plain', t(kind === 'cancelled' ? 'opRetryCancelled' : 'opRetry'))];
    }
    return `${note ? `<p class="ollama-push-multiline">${esc(note)}</p>` : ''}<div class="ollama-push-actions">${buttons.join('')}</div>`;
  }

  // The name the push copied the model to on the server, and its removal.
  function copyHtml(task) {
    if (task.copy_removed) return `<p class="ollama-push-hint">${esc(t('opCopyRemoved', { target: task.target }))}</p>`;
    if (!task.copy_removable) return '';
    return `
      <div class="ollama-push-copy">
        <p>${esc(t('opCopyKept', { target: task.target }))}</p>
        <p class="ollama-push-hint">${esc(t('opCopyRemoveHelp', { target: task.target, source: task.source }))}</p>
        ${task.status === 'completed' ? '' : `<p class="ollama-push-hint">${esc(t('opCopyKeepForRetry'))}</p>`}
        <button type="button" class="secondary" data-op-remove-copy data-op-key="remove-copy"${push.busy ? ' disabled' : ''}>${esc(t(push.busy === 'remove' ? 'opRemovingCopy' : 'opRemoveCopy', { target: task.target }))}</button>
      </div>`;
  }

  function outcomeHtml(task) {
    const replaced = task.replaced_existing ? `<p class="ollama-push-hint">${esc(t('opReplacedNote', { target: task.target }))}</p>` : '';
    if (task.status === 'completed') {
      return `
        <div class="ollama-push-outcome completed">
          <p>${esc(t('opDoneText'))} ${task.hub_url ? ollamaLink(task.hub_url) : `<code>${esc(task.target)}</code>`}</p>
          ${task.pull_command ? `<p class="ollama-push-hint">${esc(t('opPullLabel'))}</p><div class="ollama-push-command"><code data-op-command>${esc(task.pull_command)}</code><button type="button" class="chart-button" data-op-copy data-op-key="copy">${esc(t('opCopy'))}</button></div>` : ''}
          ${replaced}
          <p class="ollama-push-hint">${esc(t('opNoteHub'))}</p>
        </div>${copyHtml(task)}`;
    }
    if (!['failed', 'cancelled'].includes(task.status)) return '';
    const cancelled = task.status === 'cancelled';
    // Ollama's own words keep their line breaks; the server's zh-TW text too.
    const parts = [
      cancelled ? `<p>${esc(t('opCancelledText'))}</p>` : '',
      task.error ? `<p class="ollama-push-multiline${cancelled ? ' ollama-push-hint' : ''}">${esc(task.error)}</p>` : '',
      task.raw_error ? `<div class="ollama-push-raw"><span>${esc(t('opRawText'))}</span><pre>${esc(task.raw_error)}</pre></div>` : '',
      task.signin_url ? `<p>${ollamaLink(task.signin_url, t('opSigninLink'))}</p>` : '',
      replaced,
    ];
    return `<div class="ollama-push-outcome ${cancelled ? 'cancelled' : 'failed'}">${parts.join('')}${retryHtml(task)}</div>${copyHtml(task)}`;
  }

  function pushCardHtml() {
    const task = push.task;
    const stale = push.error ? `<p class="ollama-push-alert" role="status">${esc(t('opStatusError', { error: push.error }))}</p>` : '';
    if (!task) return stale;
    const cancelling = task.status === 'cancelling' || push.busy === 'cancel';
    const meta = [
      task.base_url ? `<span class="ollama-address" title="${esc(task.base_url)}">${esc(task.base_url)}</span>` : '',
      task.signed_in_as ? `<span>${esc(t('opMetaAccount', { user: task.signed_in_as }))}</span>` : '',
      task.started_at || task.created_at ? `<span>${esc(t('opMetaStarted', { time: when(task.started_at || task.created_at) }))}</span>` : '',
      task.finished_at ? `<span>${esc(t('opMetaFinished', { time: when(task.finished_at) }))}</span>` : '',
    ].join('');
    const warnings = (task.warnings || []).length
      ? `<ul class="ollama-push-warnings">${task.warnings.map((text) => `<li>${esc(text)}</li>`).join('')}</ul>` : '';
    const active = task.active ? `
      <div class="ollama-push-cancel">
        <button type="button" class="danger" data-op-cancel data-op-key="cancel"${cancelling || push.busy ? ' disabled' : ''}>${esc(t(cancelling ? 'opCancelling' : 'opCancel'))}</button>
        <p>${esc(t('opCancelHelp'))}</p>
      </div>
      <p class="ollama-push-hint">${esc(t('opRunsInOllama', { idle: durationText(task.idle_timeout ?? 600) }))}</p>` : '';
    return `
      ${stale}
      <div class="ollama-push-head">
        <span class="status-badge ${task.active ? 'running' : esc(task.status)}">${esc(t(`opStatus_${task.status}`))}</span>
        <h3 id="ollamaPushTitle" tabindex="-1">${esc(t('opTitle'))}</h3>
        <span class="ollama-push-percent" data-op-live="percent"></span>
      </div>
      <p class="ollama-push-names"><code>${esc(task.source)}</code><span class="ollama-push-arrow" aria-hidden="true">→</span><span class="sr-only">${esc(t('opArrow'))}</span><code>${esc(task.target)}</code></p>
      <div class="ollama-summary ollama-push-meta">${meta}</div>
      <div class="progress-track" role="progressbar" aria-label="${esc(t('opProgress'))}" aria-valuemin="0" aria-valuemax="100" data-op-live="track"><div data-op-live="bar"></div></div>
      <dl class="ollama-facts ollama-push-stats">
        <div><dt>${esc(t('opStatOllama'))}</dt><dd data-op-live="line"></dd></div>
        <div><dt>${esc(t('opStatBytes'))}</dt><dd data-op-live="bytes"></dd></div>
        ${task.active ? `<div><dt>${esc(t('opStatRate'))}</dt><dd data-op-live="rate"></dd></div><div><dt>${esc(t('opStatEta'))}</dt><dd data-op-live="eta"></dd></div>` : ''}
        <div><dt>${esc(t('opStatLayers'))}</dt><dd data-op-live="layers"></dd></div>
      </dl>
      ${warnings}${outcomeHtml(task)}${active}
      ${push.actionError ? `<p class="ollama-push-alert" role="alert">${esc(push.actionError)}</p>` : ''}
      <div class="ollama-push-log"><span>${esc(t('opLog'))}</span><pre data-op-live="log" tabindex="0"></pre></div>`;
  }

  // What changes with every poll: bytes, rate, status line and log.
  function updatePushLive() {
    const area = el('#ollamaPush');
    const task = push.task;
    if (!area || !task) return;
    const live = (name) => area.querySelector(`[data-op-live="${name}"]`);
    const done = Number(task.bytes_completed) || 0;
    const total = Number(task.bytes_total) || 0;
    let percent = task.percent !== null && task.percent !== undefined && Number.isFinite(Number(task.percent))
      ? Number(task.percent) : (total ? (done * 100) / total : null);
    if (task.status === 'completed') percent = 100;
    if (percent !== null) percent = Math.min(100, Math.max(0, percent));
    setText(live('percent'), percent === null ? '' : `${new Intl.NumberFormat(state.locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(percent)}%`);
    const bar = live('bar');
    if (bar) bar.style.width = `${percent ?? 0}%`;
    const track = live('track');
    if (track) {
      if (percent === null) track.removeAttribute('aria-valuenow');
      else track.setAttribute('aria-valuenow', percent.toFixed(1));
    }
    // Ollama's status text is English and raw; before the first one, what the task does.
    setText(live('line'), task.status_line || (task.active ? t(`opPhase_${task.status}`, { target: task.target }) : '—'));
    setText(live('bytes'), total ? `${formatBytes(done)} / ${formatBytes(total)}` : (done ? formatBytes(done) : '—'));
    const rate = Number(task.rate_bytes_per_s) || 0;
    setText(live('rate'), rate > 0 ? `${formatBytes(rate)}/s` : '—');
    setText(live('eta'), rate > 0 && total > done ? t('opEta', { time: durationText((total - done) / rate) }) : '—');
    setText(live('layers'), task.layers_seen ? `${number(task.layers_done || 0)} / ${number(task.layers_seen)}` : '—');
    const log = live('log');
    if (log) {
      const text = (task.log || []).join('\n') || t('opLogEmpty');
      if (log.textContent !== text) {
        const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
        log.textContent = text;
        if (nearBottom) log.scrollTop = log.scrollHeight;
      }
    }
  }

  // The card is redrawn when what it offers changes, otherwise only its live parts.
  function renderPush() {
    const area = el('#ollamaPush');
    if (!area) return;
    const task = push.task;
    area.hidden = !task && !push.error;
    if (area.hidden) {
      area.innerHTML = '';
      push.shape = '';
    } else {
      const shape = JSON.stringify([state.locale, push.busy, push.actionError, push.error, task && [
        task.id, task.status, task.error_kind, task.error, task.raw_error, task.signin_url, task.hub_url, task.pull_command,
        task.copy_removable, task.copy_removed, task.replaced_existing, task.signed_in_as, task.warnings, task.started_at, task.finished_at,
      ]]);
      if (shape !== push.shape) {
        const focusKey = document.activeElement?.dataset?.opKey;
        area.innerHTML = pushCardHtml();
        push.shape = shape;
        if (focusKey) area.querySelector(`[data-op-key="${focusKey}"]`)?.focus();
      }
      updatePushLive();
    }
    updateForm();
  }

  // What a poll brings that the rest of the panel needs: a push that started
  // (here or in another tab) or ended changes which models are in use, and a
  // finished copy puts the target name in the list.
  function noteChange(previous, task) {
    // A restarted WebUI no longer knows the push: its marks in the list go.
    if (!task) { if (previous?.active && pageOpen()) refresh(); return; }
    const same = previous && previous.id === task.id;
    const started = task.active && !same;
    const ended = same && previous.active && !task.active;
    const copied = same && previous.status === 'copying' && task.status !== 'copying' && task.copied;
    if ((started || ended || copied) && pageOpen()) refresh();
    if (ended) toast(t(`opDone_${task.status}`, { target: task.target }));
  }

  async function loadPush() {
    const id = ++push.request;
    const result = await request('/api/ollama/push', { seconds: PUSH_SECONDS.status });
    if (id !== push.request) return;
    const data = result.ok ? result.data : null;
    if (!data || typeof data !== 'object' || !('task' in data)) {
      // The last task stays, under the reason it may be out of date.
      push.error = data ? t('omBadAnswer') : refusalText(result);
      renderPush();
      return;
    }
    const previous = push.task;
    const wasLoaded = push.loaded;
    Object.assign(push, { task: data.task, loaded: true, error: null });
    if (data.namespace !== undefined) {
      const known = push.namespace;
      push.namespace = data.namespace;
      // A form opened before the stored namespace came in gets it, unless typed in.
      const form = push.form;
      if (form && !form.edited && !known && data.namespace && !namespaceOf(form.value)) {
        form.value = defaultTarget(form.name, data.namespace);
        const input = el('[data-op-target]');
        if (input) input.value = form.value;
      }
    }
    if (wasLoaded) noteChange(previous, push.task);
    renderPush();
  }

  function stopPushPolling() {
    window.clearTimeout(push.timer);
    push.timer = 0;
  }

  function schedulePush() {
    stopPushPolling();
    if (document.hidden || !pageOpen()) return;
    push.timer = window.setTimeout(async () => {
      push.timer = 0;
      await loadPush();
      schedulePush();
    }, push.task?.active ? PUSH_POLL.active : PUSH_POLL.idle);
  }

  async function openPage() {
    stopPushPolling();
    await loadPush();
    schedulePush();
  }

  // --- hooks for app.js -----------------------------------------------------

  function init() {
    el('#ollamaManagerRefresh').addEventListener('click', refresh);
    el('#ollamaManager').addEventListener('click', (event) => {
      const button = event.target.closest('button');
      if (!button || button.disabled) return;
      if (button.hasAttribute('data-om-retry')) refresh();
      else if (button.dataset.omToggle !== undefined) toggleDetails(Number(button.dataset.omToggle));
      else if (button.dataset.omDetailsRetry !== undefined) loadDetails(Number(button.dataset.omDetailsRetry));
      else if (button.dataset.omDelete !== undefined) openDelete(Number(button.dataset.omDelete), button);
      else if (button.dataset.omRename !== undefined) openRename(Number(button.dataset.omRename), button);
      else if (button.hasAttribute('data-om-notice-dismiss')) dismissNotice();
      else if (button.dataset.opOpen !== undefined) openPushForm(Number(button.dataset.opOpen));
      else if (button.hasAttribute('data-op-close')) closePushForm();
      else if (button.hasAttribute('data-op-recheck')) checkAccount();
      else if (button.hasAttribute('data-op-cancel')) cancelPush();
      else if (button.dataset.opRetry !== undefined) retryPush(button.dataset.opRetry);
      else if (button.hasAttribute('data-op-edit')) editTarget();
      else if (button.hasAttribute('data-op-remove-copy')) removeCopy();
      else if (button.hasAttribute('data-op-copy')) copyCommand(button);
    });
    el('#ollamaManager').addEventListener('submit', (event) => {
      if (!event.target.matches('[data-op-form]')) return;
      event.preventDefault();
      startFromForm();
    });
    el('#ollamaManager').addEventListener('input', (event) => { if (event.target.matches('[data-op-target]')) noteTyping(event.target); });
    el('#ollamaManager').addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && event.target.closest?.('[data-op-form]')) closePushForm();
    });
    // The push polls only while someone can see it.
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) stopPushPolling();
      else if (pageOpen()) openPage();
    });
    // The address field is the panel's address too: a committed change reloads it.
    el('#ollamaBaseUrl').addEventListener('change', () => { if (pageOpen()) refresh(); });
    el('#ollamaDeleteCancel').addEventListener('click', closeDelete);
    el('#ollamaDeleteConfirm').addEventListener('click', confirmDelete);
    el('#ollamaDeleteModal').addEventListener('click', (event) => { if (event.target.id === 'ollamaDeleteModal') closeDelete(); });
    el('#ollamaDeleteModal').addEventListener('keydown', trapFocus);
    el('#ollamaRenameCancel').addEventListener('click', closeRename);
    el('#ollamaRenameConfirm').addEventListener('click', confirmRename);
    el('#ollamaRenameModal').addEventListener('click', (event) => { if (event.target.id === 'ollamaRenameModal') closeRename(); });
    el('#ollamaRenameModal').addEventListener('keydown', trapFocus);
    el('#ollamaRenameInput').addEventListener('input', () => {
      if (panel.pendingRename) panel.pendingRename.error = null;
      updateRename();
    });
    el('#ollamaRenameInput').addEventListener('keydown', (event) => {
      // Not the Enter that ends an input method's composition.
      if (event.key !== 'Enter' || event.isComposing || event.keyCode === 229) return;
      event.preventDefault();
      confirmRename();
    });
    document.addEventListener('keydown', (event) => {
      if (event.key !== 'Escape' || event.isComposing) return;
      if (!el('#ollamaDeleteModal').hidden) closeDelete();
      else if (!el('#ollamaRenameModal').hidden) closeRename();
    });
  }

  function configure(system) {
    if (system?.ollama_base_url) panel.defaultAddress = system.ollama_base_url;
    const timeouts = system?.ollama_manager_timeouts;
    // A server without the rename deadline leaves the default.
    if (timeouts) ['list', 'show', 'delete', 'rename'].forEach((kind) => { if (Number(timeouts[kind]) > 0) panel.timeouts[kind] = Number(timeouts[kind]); });
  }

  // The import's poll: a model it just created belongs in the list. (Opening
  // the page loads the list anyway, so only an open page needs telling.)
  function noteImport(item) {
    if (!item) return;
    const previous = panel.lastImport;
    panel.lastImport = { id: item.id, status: item.status };
    const finished = previous && previous.id === item.id
      && ['queued', 'running'].includes(previous.status) && item.status === 'completed';
    if (finished && pageOpen()) refresh();
  }

  return { init, configure, refresh, render, noteImport, openPage, leavePage: stopPushPolling };
})();
