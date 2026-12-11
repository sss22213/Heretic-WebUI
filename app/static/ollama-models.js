// The Ollama model manager on the "模型與 Ollama" page: every model the Ollama
// server at the page's address holds, which are loaded, details on demand, and
// delete. Loaded before app.js, which calls ollamaModels.init() once,
// configure() with /api/system, refresh() when the page opens, render() when
// the language changes and noteImport() with every poll of the Ollama import.
//
// The server gives each call a hard deadline and answers "not reachable" when
// it passes; the browser has a deadline of its own, a little longer, so the
// panel never stays on "loading". Nothing polls: the list loads when the page
// opens, on the refresh button, after a delete and when an import finishes.
//
// Everything Ollama sends (names, templates, licenses) is untrusted text and
// goes through esc() or textContent; attributes carry list indices, not names.

const ollamaModels = (() => {
  // Seconds the browser waits past the server's deadline for its answer.
  const BROWSER_MARGIN = 4;
  const panel = {
    phase: 'idle', data: null, problem: null, address: '', defaultAddress: '',
    request: 0, controller: null, timeouts: { list: 5, show: 8, delete: 30 },
    details: new Map(), lastImport: null,
    pendingDelete: null, deleting: false, returnFocus: null,
  };
  const el = (selector) => document.querySelector(selector);
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (character) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[character]));
  const number = (value) => new Intl.NumberFormat(state.locale).format(value);
  // formatTime throws on a date it cannot read; Ollama's text is shown as it is then.
  const when = (value) => { try { return formatTime(value); } catch (_) { return String(value); } };
  const pageOpen = () => el('#ollamaView')?.classList.contains('active');
  const typedAddress = () => (el('#ollamaBaseUrl')?.value || '').trim();

  // fetch with a deadline of its own; never throws.
  async function request(path, { method = 'GET', seconds, signal } = {}) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), seconds * 1000);
    const forward = () => controller.abort();
    signal?.addEventListener('abort', forward);
    try {
      const response = await fetch(path, { method, signal: controller.signal, headers: { Accept: 'application/json' } });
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
    const badges = [
      model.loaded ? `<span class="status-badge loaded" title="${esc(model.expires_at ? t('omLoadedUntil', { time: when(model.expires_at) }) : '')}">${esc(t('omLoaded'))}${model.size_vram ? ` · ${esc(formatBytes(model.size_vram))}` : ''}</span>` : '',
      model.in_use ? `<span class="status-badge running" title="${esc(model.in_use)}">${esc(t('omInUse'))}</span>` : '',
    ].join('');
    const deleteLabel = model.in_use ? model.in_use : t('omDeleteModel', { name: model.name });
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
            <button type="button" class="model-delete" data-om-delete="${index}" data-om-key="delete-${index}" ${model.in_use ? 'disabled' : ''} title="${esc(deleteLabel)}" aria-label="${esc(deleteLabel)}">×</button>
          </div>
        </div>
        <div class="ollama-model-details" id="ollamaModelDetails${index}" ${open ? '' : 'hidden'}>${open ? renderDetails(index) : ''}</div>
      </article>`;
  }

  function render() {
    const status = el('#ollamaManagerStatus');
    const list = el('#ollamaManagerList');
    if (!status || !list) return;
    // Re-rendering replaces the buttons; keep the keyboard where it was.
    const focusKey = document.activeElement?.dataset?.omKey;
    const data = panel.data;
    el('#ollamaManagerCount').textContent = panel.phase === 'ok' ? number(data.count) : '—';
    list.setAttribute('aria-busy', panel.phase === 'loading' ? 'true' : 'false');
    if (panel.phase === 'idle') {
      status.innerHTML = ''; list.innerHTML = '';
    } else if (panel.phase === 'loading') {
      status.innerHTML = `<div class="ollama-state loading"><span class="ollama-spinner" aria-hidden="true"></span><span>${esc(t('omLoading', { address: panel.address || '—', seconds: panel.timeouts.list }))}</span></div>`;
      // The same server's list stays, dimmed, until the answer replaces it.
      if (!panel.data) list.innerHTML = '';
    } else if (panel.phase === 'ok') {
      status.innerHTML = renderSummary(data);
      list.innerHTML = data.models.length
        ? data.models.map(renderModel).join('')
        : `<div class="empty-state">${esc(t('omEmpty'))}</div>`;
    } else {
      status.innerHTML = renderProblem(panel.problem);
      list.innerHTML = '';
    }
    if (focusKey) list.querySelector(`[data-om-key="${focusKey}"]`)?.focus();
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
    if (!model || model.in_use) return;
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

  function trapFocus(event) {
    if (event.key !== 'Tab' || el('#ollamaDeleteModal').hidden) return;
    const buttons = [...el('#ollamaDeleteModal').querySelectorAll('button:not([disabled])')];
    if (!buttons.length) { event.preventDefault(); return; }
    const first = buttons[0]; const last = buttons[buttons.length - 1];
    if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
    else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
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
    });
    // The address field is the panel's address too: a committed change reloads it.
    el('#ollamaBaseUrl').addEventListener('change', () => { if (pageOpen()) refresh(); });
    el('#ollamaDeleteCancel').addEventListener('click', closeDelete);
    el('#ollamaDeleteConfirm').addEventListener('click', confirmDelete);
    el('#ollamaDeleteModal').addEventListener('click', (event) => { if (event.target.id === 'ollamaDeleteModal') closeDelete(); });
    el('#ollamaDeleteModal').addEventListener('keydown', trapFocus);
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !el('#ollamaDeleteModal').hidden) closeDelete();
    });
  }

  function configure(system) {
    if (system?.ollama_base_url) panel.defaultAddress = system.ollama_base_url;
    const timeouts = system?.ollama_manager_timeouts;
    if (timeouts) ['list', 'show', 'delete'].forEach((kind) => { if (Number(timeouts[kind]) > 0) panel.timeouts[kind] = Number(timeouts[kind]); });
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

  return { init, configure, refresh, render, noteImport };
})();
