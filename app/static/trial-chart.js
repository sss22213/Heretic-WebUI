// The trial chart of the selected job: what every finished trial scored, drawn
// from /api/jobs/{id}/trial-history, so a running search can be watched without
// reading its log. Three plots share one hovered trial: refusals over the
// trials, KL over the trials, and KL against refusals with the front.
//
// One hue carries the trials; the ones above a limit of the job (on refusals,
// on KL, or both) are gray, and what is worked out from the trials (the running
// median, the front) is drawn in ink. Loaded before app.js, which calls initTrialChart() and then
// refreshTrialChart() on its poller.

// KL divergence spans a few thousandths to tens within one job, so it is drawn
// on a log scale. Heretic prints four decimals: anything below this, 0 included,
// is drawn on the bottom line, which is then labelled "≤".
const CHART_KL_FLOOR = 0.001;
// How many of the latest trials the running median is taken over.
const CHART_MEDIAN_WINDOW = 20;
// A trial takes about a minute and the log is read whole on every request.
const CHART_REFRESH_MS = 10000;
const CHART_SVG = 'http://www.w3.org/2000/svg';
const CHART_PLOTS = { refusals: '#trialRefusalPlot', kl: '#trialKlPlot', tradeoff: '#trialTradeoffPlot' };

const trialChart = {
  jobId: null, data: null, request: 0, fetchedAt: 0, fetchedOffset: -1, fetchedStatus: null,
  hover: null, anchor: null, panels: {}, tableOpen: false,
  collapsed: localStorage.getItem('heretic-trial-chart') === 'collapsed',
};

function chartNode(name, attributes = {}, text = null) {
  const node = document.createElementNS(CHART_SVG, name);
  Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
  if (text !== null) node.textContent = text;
  return node;
}

function chartElement(name, className = '', text = null) {
  const node = document.createElement(name);
  if (className) node.className = className;
  if (text !== null) node.textContent = text;
  return node;
}

const formatKl = (value) => value.toFixed(4);
const formatRefusals = (trial) => `${trial.refusals}/${trial.denominator}`;
// A limit as it was typed in, short of digits nobody typed.
const formatKlLimit = (value) => String(Number(value.toPrecision(3)));

// The job's limits in what the plots are drawn in: refusals as a count of the
// evaluation prompts (unknown until the log names how many there are), KL as it is.
function chartRefusalLimit(data) {
  const count = data.refusal_limit ? data.refusal_limit.count : null;
  return typeof count === 'number' ? count : null;
}
const chartKlLimit = (data) => (typeof data.kl_limit === 'number' ? data.kl_limit : null);
const chartHasLimit = (data) => Boolean(data.refusal_limit) || chartKlLimit(data) !== null;
// Which of them a trial is above, in words.
const chartOverNotes = (trial) => [trial.over_refusal_limit ? t('chartTipOver') : '', trial.over_kl_limit ? t('chartTipOverKl') : ''];

// Ticks at round numbers, at most `limit` of them, never closer than 1.
function chartStep(span, limit) {
  let magnitude = 1;
  for (;;) {
    for (const factor of [1, 2, 5]) if (span / (factor * magnitude) <= limit) return factor * magnitude;
    magnitude *= 10;
  }
}

function chartTicks(from, to, limit) {
  const step = chartStep(to - from, limit);
  const ticks = [];
  for (let value = Math.ceil(from / step) * step; value <= to; value += step) ticks.push(value);
  return ticks;
}

function chartMedian(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

// Where a trial is in the search: handed over from another job or typed into
// the form, sampled at random, or proposed by the sampler from the trials before it.
function trialPhase(trial, data) {
  if (trial.trial <= data.seed_trials) {
    const job = state.jobs.find((entry) => entry.id === trialChart.jobId);
    return job && !job.request.seed_source ? 'chartPhaseSeedTyped' : 'chartPhaseSeed';
  }
  if (data.startup_trials !== null && trial.trial <= data.startup_trials) return 'chartPhaseStartup';
  return 'chartPhaseGuided';
}

// The scales the three plots share: trial numbers, refusal counts, and KL by
// its exponent. A plot maps them onto its own pixels.
function chartScales(data) {
  const trials = data.trials;
  // The axis ends at a round number past the newest trial and not at the last
  // trial of the job: an hour into a long search its trials would otherwise sit
  // in a sliver on the left. It moves on a few times in a job, not on every trial.
  const newest = Math.max(...trials.map((trial) => trial.trial));
  const round = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000].find((value) => value >= newest) || newest;
  const lastTrial = data.total >= newest ? Math.min(round, data.total) : round;
  const denominator = Math.max(...trials.map((trial) => trial.denominator));
  const values = trials.map((trial) => Math.max(trial.kl, CHART_KL_FLOOR));
  // The KL limit is on the axis wherever the trials are: they are read against it.
  const klLimit = chartKlLimit(data);
  if (klLimit !== null) values.push(Math.max(klLimit, CHART_KL_FLOOR));
  // The axis runs between the 1-2-5 values that enclose the trials, so that
  // the decade below the lowest one is not left empty.
  const steps = chartKlSteps(Math.min(...values), Math.max(...values));
  const low = steps[0];
  const high = steps[steps.length - 1];
  // Many decades leave no room for the 2 and 5 between the powers of ten.
  const powers = steps.filter((value, index) => index === 0 || Math.abs(Math.log10(value) - Math.round(Math.log10(value))) < 1e-9);
  const clipped = trials.some((trial) => trial.kl < low);
  return {
    lastTrial, denominator, klLow: Math.log10(low), klHigh: Math.log10(high),
    trialTicks: chartTicks(0, lastTrial, 8).filter((value) => value > 0),
    refusalTicks: chartTicks(0, denominator, 5),
    klTicks: (steps.length <= 8 ? steps : powers).map((value) => ({
      value,
      label: (clipped && value === low ? '≤' : '') + (value >= 1 ? String(Math.round(value)) : value.toFixed(Math.max(0, -Math.floor(Math.log10(value) + 1e-9)))),
    })),
    klExponent: (kl) => Math.log10(Math.max(kl, low)),
  };
}

// The values 1, 2 and 5 times a power of ten from the last one at or below
// `from` to the first one at or above `to`, and at least four of them.
function chartKlSteps(from, to) {
  const steps = [];
  for (let exponent = Math.floor(Math.log10(from)) - 1; steps.length < 60; exponent += 1) {
    for (const factor of [1, 2, 5]) {
      const value = Number((factor * 10 ** exponent).toPrecision(1));
      if (value <= from * (1 + 1e-9)) steps.length = 0;
      steps.push(value);
      if (value >= to * (1 - 1e-9) && steps.length >= 4) return steps;
    }
  }
  return steps;
}

const chartLinear = (from, to, start, end) => (value) => start + ((value - from) / (to - from || 1)) * (end - start);

function chartDotRadius(count) {
  if (count > 200) return 2.5;
  return count > 60 ? 3 : 4;
}

function drawDots(parent, trials, position, radius) {
  trials.forEach((trial) => {
    const [x, y] = position(trial);
    parent.appendChild(chartNode('circle', {
      cx: x.toFixed(1), cy: y.toFixed(1), r: radius, 'stroke-width': radius >= 4 ? 2 : 0.75,
      class: trial.over_limit ? 'chart-dot over' : 'chart-dot',
    }));
  });
}

// The newest trial: a ring around its dot, kept clear of the dots under it.
// Its number is in the figures above the plots.
function drawLatest(parent, trial, position) {
  const [x, y] = position(trial);
  parent.appendChild(chartNode('circle', { cx: x.toFixed(1), cy: y.toFixed(1), r: 7, class: 'chart-latest-halo' }));
  parent.appendChild(chartNode('circle', { cx: x.toFixed(1), cy: y.toFixed(1), r: 7, class: 'chart-latest' }));
}

// A value the plot is read against (the limit, the unmodified model): its
// line, and its number on the axis in place of the ticks it would sit on.
function chartMarkLabels(svg, marks, ticks, place) {
  marks.forEach((mark) => svg.appendChild(chartNode('text', { ...place(mark.at), class: 'chart-mark' }, mark.label)));
  return ticks.filter((tick) => marks.every((mark) => Math.abs(mark.at - tick.at) >= mark.clearance));
}

function preparePlot(key, height) {
  const svg = $(CHART_PLOTS[key]);
  const width = Math.max(200, Math.floor(svg.parentElement.clientWidth));
  svg.replaceChildren();
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.setAttribute('height', height);
  return { svg, width, height };
}

// Refusals or KL of every trial over the trial numbers.
function drawTimePlot(key, data, scales, options) {
  const { svg, width, height } = preparePlot(key, options.height);
  const bounds = { left: 40, right: width - 12, top: options.startupLabel ? 20 : 10, bottom: height - (options.trialLabels ? 30 : 10) };
  const x = chartLinear(0.5, scales.lastTrial + 0.5, bounds.left, bounds.right);
  const y = options.scale(bounds);
  const position = (trial) => [x(trial.trial), y(options.value(trial))];

  if (options.limit !== null) {
    svg.appendChild(chartNode('rect', { x: bounds.left, y: bounds.top, width: bounds.right - bounds.left, height: Math.max(0, y(options.limit) - bounds.top), class: 'chart-over' }));
  }
  options.ticks.forEach((tick) => {
    svg.appendChild(chartNode('line', { x1: bounds.left, x2: bounds.right, y1: y(tick.value), y2: y(tick.value), class: tick.value === options.ticks[0].value ? 'chart-axis' : 'chart-grid' }));
  });
  const marks = (options.references || []).map((reference) => ({ ...reference, at: y(reference.value), clearance: 10 }));
  marks.forEach((mark) => svg.appendChild(chartNode('line', { x1: bounds.left, x2: bounds.right, y1: mark.at, y2: mark.at, class: mark.className })));
  chartMarkLabels(svg, marks, options.ticks.map((tick) => ({ ...tick, at: y(tick.value) })), (at) => ({ x: bounds.left - 7, y: at + 3.5, 'text-anchor': 'end' }))
    .forEach((tick) => svg.appendChild(chartNode('text', { x: bounds.left - 7, y: tick.at + 3.5, 'text-anchor': 'end' }, tick.label)));
  scales.trialTicks.forEach((tick) => {
    svg.appendChild(chartNode('line', { x1: x(tick), x2: x(tick), y1: bounds.bottom, y2: bounds.bottom + 4, class: 'chart-axis' }));
    if (options.trialLabels) svg.appendChild(chartNode('text', { x: x(tick), y: bounds.bottom + 15, 'text-anchor': 'middle' }, String(tick)));
  });
  if (options.trialLabels) svg.appendChild(chartNode('text', { x: (bounds.left + bounds.right) / 2, y: height - 2, 'text-anchor': 'middle' }, t('chartAxisTrial')));

  // Where the sampler takes over from the random trials.
  const startup = data.startup_trials;
  if (startup && startup < scales.lastTrial) {
    const edge = x(startup + 0.5);
    svg.appendChild(chartNode('line', { x1: edge, x2: edge, y1: bounds.top, y2: bounds.bottom, class: 'chart-reference' }));
    // Named above the plot, where no trial can be under the words.
    if (options.startupLabel) {
      const left = edge > bounds.right - 110;
      svg.appendChild(chartNode('text', { x: left ? edge + 3 : edge - 3, y: bounds.top - 7, 'text-anchor': left ? 'end' : 'start', class: 'chart-mark' }, t('chartStartupEnds')));
    }
  }

  drawDots(svg, data.trials, position, chartDotRadius(data.trials.length));
  // The middle of the latest trials: where the search is spending them.
  const values = data.trials.map(options.value);
  const points = [];
  for (let index = 4; index < values.length; index += 1) {
    const median = chartMedian(values.slice(Math.max(0, index + 1 - CHART_MEDIAN_WINDOW), index + 1));
    points.push(`${x(data.trials[index].trial).toFixed(1)},${y(median).toFixed(1)}`);
  }
  if (points.length > 1) svg.appendChild(chartNode('polyline', { points: points.join(' '), class: 'chart-median' }));
  drawLatest(svg, data.trials[data.trials.length - 1], position);

  const hover = svg.appendChild(chartNode('g'));
  trialChart.panels[key] = {
    svg, hover, bounds, position,
    // The pointer only has to be at a trial's height on the axis, not on its dot.
    nearest: (pointerX) => {
      let best = null;
      data.trials.forEach((trial) => {
        const distance = Math.abs(x(trial.trial) - pointerX);
        if (best === null || distance < best.distance) best = { trial, distance };
      });
      return best && best.trial;
    },
    mark: (trial) => {
      const [cx, cy] = position(trial);
      hover.appendChild(chartNode('line', { x1: cx, x2: cx, y1: bounds.top, y2: bounds.bottom, class: 'chart-crosshair' }));
      hover.appendChild(chartNode('circle', { cx, cy, r: 4.5, class: 'chart-hover-dot' }));
    },
  };
}

// KL against refusals: every trial, and the front of the ones no other beats.
function drawTradeoffPlot(data, scales, height) {
  const { svg, width } = preparePlot('tradeoff', height);
  const bounds = { left: 40, right: width - 12, top: 10, bottom: height - 30 };
  const x = chartLinear(0, scales.denominator, bounds.left, bounds.right);
  const y = chartLinear(scales.klLow, scales.klHigh, bounds.bottom, bounds.top);
  const position = (trial) => [x(trial.refusals), y(scales.klExponent(trial.kl))];
  const limit = chartRefusalLimit(data);
  const klLimit = chartKlLimit(data);

  // What the optimizer does not accept: right of the refusal limit, and above
  // the KL limit. Two areas that do not overlap, so the corner is not darker.
  const refusalEdge = limit === null ? bounds.right : x(limit);
  const klEdge = klLimit === null ? bounds.top : y(scales.klExponent(klLimit));
  if (limit !== null) {
    svg.appendChild(chartNode('rect', { x: refusalEdge, y: bounds.top, width: Math.max(0, bounds.right - refusalEdge), height: bounds.bottom - bounds.top, class: 'chart-over' }));
  }
  if (klLimit !== null) {
    svg.appendChild(chartNode('rect', { x: bounds.left, y: bounds.top, width: Math.max(0, refusalEdge - bounds.left), height: Math.max(0, klEdge - bounds.top), class: 'chart-over' }));
  }
  scales.klTicks.forEach((tick, index) => {
    const at = y(Math.log10(tick.value));
    svg.appendChild(chartNode('line', { x1: bounds.left, x2: bounds.right, y1: at, y2: at, class: index ? 'chart-grid' : 'chart-axis' }));
  });
  const klMarks = klLimit === null ? [] : [{ at: klEdge, label: formatKlLimit(klLimit), clearance: 10 }];
  klMarks.forEach((mark) => svg.appendChild(chartNode('line', { x1: bounds.left, x2: bounds.right, y1: mark.at, y2: mark.at, class: 'chart-limit' })));
  chartMarkLabels(svg, klMarks, scales.klTicks.map((tick) => ({ label: tick.label, at: y(Math.log10(tick.value)) })), (at) => ({ x: bounds.left - 7, y: at + 3.5, 'text-anchor': 'end' }))
    .forEach((tick) => svg.appendChild(chartNode('text', { x: bounds.left - 7, y: tick.at + 3.5, 'text-anchor': 'end' }, tick.label)));
  scales.refusalTicks.forEach((tick) => {
    svg.appendChild(chartNode('line', { x1: x(tick), x2: x(tick), y1: bounds.bottom, y2: bounds.bottom + 4, class: 'chart-axis' }));
  });
  const marks = limit === null ? [] : [{ at: refusalEdge, label: formatCount(limit), clearance: 16 }];
  marks.forEach((mark) => svg.appendChild(chartNode('line', { x1: mark.at, x2: mark.at, y1: bounds.top, y2: bounds.bottom, class: 'chart-limit' })));
  chartMarkLabels(svg, marks, scales.refusalTicks.map((tick) => ({ label: String(tick), at: x(tick) })), (at) => ({ x: at, y: bounds.bottom + 15, 'text-anchor': 'middle' }))
    .forEach((tick) => svg.appendChild(chartNode('text', { x: tick.at, y: bounds.bottom + 15, 'text-anchor': 'middle' }, tick.label)));
  svg.appendChild(chartNode('text', { x: (bounds.left + bounds.right) / 2, y: height - 2, 'text-anchor': 'middle' }, t('chartAxisRefusals')));

  const front = data.trials.filter((trial) => trial.front_index !== null).sort((a, b) => a.front_index - b.front_index);
  drawDots(svg, data.trials.filter((trial) => trial.front_index === null), position, chartDotRadius(data.trials.length));
  // A staircase: between two front trials nothing better than the first is known.
  if (front.length > 1) {
    const steps = [];
    front.forEach((trial, index) => {
      const [cx, cy] = position(trial);
      if (index) steps.push(`${cx.toFixed(1)},${position(front[index - 1])[1].toFixed(1)}`);
      steps.push(`${cx.toFixed(1)},${cy.toFixed(1)}`);
    });
    svg.appendChild(chartNode('polyline', { points: steps.join(' '), class: 'chart-front' }));
  }
  drawDots(svg, front, position, 4.5);
  drawLatest(svg, data.trials[data.trials.length - 1], position);

  const hover = svg.appendChild(chartNode('g'));
  trialChart.panels.tradeoff = {
    svg, hover, bounds, position,
    // The closest dot wins, so the pointer does not have to land on one.
    nearest: (pointerX, pointerY) => {
      let best = null;
      data.trials.forEach((trial) => {
        const [cx, cy] = position(trial);
        const distance = Math.hypot(cx - pointerX, cy - pointerY);
        // Among dots on one spot the newest is the one on top.
        if (best === null || distance <= best.distance) best = { trial, distance };
      });
      return best && best.distance <= 40 ? best.trial : null;
    },
    mark: (trial) => {
      const [cx, cy] = position(trial);
      hover.appendChild(chartNode('circle', { cx, cy, r: 5, class: 'chart-hover-dot' }));
    },
  };
}

const formatCount = (value) => (Number.isInteger(value) ? String(value) : value.toFixed(1));

function renderChartStats(data) {
  const trials = data.trials;
  const latest = trials[trials.length - 1];
  const best = trials.find((trial) => trial.front_index === 0);
  const tiles = [
    [t('chartStatDone'), `${data.completed} / ${Math.max(data.total, data.completed)}`, ''],
    [t('chartStatLatest', { trial: latest.trial }), formatRefusals(latest), `KL ${formatKl(latest.kl)}`],
    [t('chartStatBest', { trial: best.trial }), formatRefusals(best), `KL ${formatKl(best.kl)}`],
  ];
  if (chartHasLimit(data)) {
    // The question a limit is set to answer: do the trials the sampler proposes land within it
    // (within both, where the job has two)?
    const guided = trials.filter((trial) => trialPhase(trial, data) === 'chartPhaseGuided');
    tiles.push([t('chartStatWithin'), guided.length ? `${guided.filter((trial) => !trial.over_limit).length} / ${guided.length}` : '—', '']);
  }
  if (data.baseline) tiles.push([t('chartStatBaseline'), formatRefusals(data.baseline), '']);
  $('#trialStats').replaceChildren(...tiles.map(([label, value, detail]) => {
    const tile = chartElement('div', 'trial-stat');
    tile.appendChild(chartElement('span', '', label));
    const strong = tile.appendChild(chartElement('strong', '', value));
    if (detail) strong.appendChild(chartElement('small', '', detail));
    return tile;
  }));
  $('#trialChartSummary').textContent = trialChart.collapsed
    ? `${tiles[0][0]} ${tiles[0][1]} · ${tiles[1][0]} ${tiles[1][1]} · ${tiles[1][2]}`
    : '';
}

function chartSwatch(kind) {
  const svg = chartNode('svg', { width: 22, height: 12, viewBox: '0 0 22 12', 'aria-hidden': 'true' });
  svg.classList.add('trial-plot-key');
  if (kind === 'dot' || kind === 'over') svg.appendChild(chartNode('circle', { cx: 11, cy: 6, r: 4, class: kind === 'over' ? 'chart-dot over' : 'chart-dot', 'stroke-width': 0 }));
  if (kind === 'median') svg.appendChild(chartNode('line', { x1: 2, x2: 20, y1: 6, y2: 6, class: 'chart-median' }));
  if (kind === 'front') {
    svg.appendChild(chartNode('polyline', { points: '2,3 11,3 11,9 20,9', class: 'chart-front' }));
    svg.appendChild(chartNode('circle', { cx: 11, cy: 3, r: 2.5, class: 'chart-dot', 'stroke-width': 0 }));
  }
  if (kind === 'latest') {
    svg.appendChild(chartNode('circle', { cx: 11, cy: 6, r: 2.5, class: 'chart-dot', 'stroke-width': 0 }));
    svg.appendChild(chartNode('circle', { cx: 11, cy: 6, r: 5, class: 'chart-latest' }));
  }
  if (kind === 'limit') svg.appendChild(chartNode('line', { x1: 2, x2: 20, y1: 6, y2: 6, class: 'chart-limit' }));
  if (kind === 'baseline') svg.appendChild(chartNode('line', { x1: 2, x2: 20, y1: 6, y2: 6, class: 'chart-baseline' }));
  return svg;
}

function renderChartLegend(data) {
  const limit = chartRefusalLimit(data);
  const klLimit = chartKlLimit(data);
  const entries = chartHasLimit(data)
    ? [['dot', t('chartLegendWithin')], ['over', t('chartLegendOver')]]
    : [['dot', t('chartLegendTrial')]];
  entries.push(['latest', t('chartLegendLatest')], ['median', t('chartLegendMedian', { count: CHART_MEDIAN_WINDOW })], ['front', t('chartLegendFront')]);
  // The lines the plots are read against, each with the number it is drawn at.
  if (limit !== null) entries.push(['limit', `${t('chartLegendLimit')} ${formatCount(limit)}`]);
  if (klLimit !== null) entries.push(['limit', `${t('chartLegendKlLimit')} ${formatKlLimit(klLimit)}`]);
  if (data.baseline) entries.push(['baseline', `${t('chartStatBaseline')} ${data.baseline.refusals}`]);
  $('#trialLegend').replaceChildren(...entries.map(([kind, label]) => {
    const entry = chartElement('span');
    entry.appendChild(chartSwatch(kind));
    entry.appendChild(document.createTextNode(label));
    return entry;
  }));
}

// What the hover shows, for readers who cannot hover: every trial as a row.
function renderChartTable(data) {
  const wrap = $('#trialTableWrap');
  wrap.hidden = !trialChart.tableOpen;
  $('#trialTableToggle').textContent = t(trialChart.tableOpen ? 'chartHideTable' : 'chartShowTable');
  $('#trialTableToggle').setAttribute('aria-expanded', String(trialChart.tableOpen));
  if (!trialChart.tableOpen || !data) { wrap.replaceChildren(); return; }
  const table = chartElement('table', 'trial-table');
  const head = table.createTHead().insertRow();
  [['chartColTrial', 'numeric'], ['chartColRefusals', 'numeric'], ['chartColKl', 'numeric'], ['chartColPhase', ''], ['chartColNotes', '']].forEach(([key, className]) => {
    const cell = chartElement('th', className, t(key));
    cell.scope = 'col';
    head.appendChild(cell);
  });
  const body = table.createTBody();
  // Newest first: that is the row a running job is opened for.
  [...data.trials].reverse().forEach((trial) => {
    const row = body.insertRow();
    if (trial.over_limit) row.className = 'over';
    const notes = [trial.front_index !== null ? t('chartTipFront') : '', ...chartOverNotes(trial)].filter(Boolean).join(' · ');
    [[String(trial.trial), 'numeric'], [formatRefusals(trial), 'numeric'], [formatKl(trial.kl), 'numeric'], [t(trialPhase(trial, data)), ''], [notes, '']].forEach(([text, className]) => {
      const cell = row.insertCell();
      cell.className = className;
      cell.textContent = text;
    });
  });
  wrap.replaceChildren(table);
}

function chartTooltip(trial, data, anchor) {
  const tooltip = $('#trialTooltip');
  const rows = [[t('chartTipRefusals'), formatRefusals(trial)], ['KL', formatKl(trial.kl)]];
  tooltip.replaceChildren(chartElement('strong', '', `Trial ${trial.trial}`), ...rows.map(([label, value]) => {
    const row = chartElement('div');
    row.appendChild(chartElement('span', '', label));
    row.appendChild(chartElement('b', '', value));
    return row;
  }));
  [t(trialPhase(trial, data)), trial.front_index !== null ? t('chartTipFront') : '', ...chartOverNotes(trial)]
    .filter(Boolean).forEach((line) => tooltip.appendChild(chartElement('em', '', line)));
  tooltip.hidden = false;
  // Beside the pointer, flipped where it would leave the panel.
  const frame = $('#trialChart').getBoundingClientRect();
  const left = anchor.x - frame.left + 14;
  const top = anchor.y - frame.top + 14;
  tooltip.style.left = `${Math.max(8, left + tooltip.offsetWidth > frame.width - 8 ? left - tooltip.offsetWidth - 28 : left)}px`;
  tooltip.style.top = `${Math.max(8, top + tooltip.offsetHeight > frame.height - 8 ? top - tooltip.offsetHeight - 28 : top)}px`;
}

// One hovered trial for all three plots, so a dot found in one is found in the others.
function setChartHover(trial, anchor = null) {
  trialChart.hover = trial ? trial.trial : null;
  trialChart.anchor = trial ? anchor : null;
  Object.values(trialChart.panels).forEach((panel) => {
    panel.hover.replaceChildren();
    if (trial) panel.mark(trial);
  });
  if (trial && anchor) chartTooltip(trial, trialChart.data, anchor);
  else $('#trialTooltip').hidden = true;
}

function bindChartPlot(key) {
  const svg = $(CHART_PLOTS[key]);
  const pointerTrial = (event) => {
    const panel = trialChart.panels[key];
    if (!panel) return null;
    // The viewBox is in the pixels the plot is drawn at, so this only undoes a zoom.
    const frame = svg.getBoundingClientRect();
    const scale = svg.viewBox.baseVal.width / frame.width || 1;
    return panel.nearest((event.clientX - frame.left) * scale, (event.clientY - frame.top) * scale);
  };
  svg.addEventListener('pointermove', (event) => {
    setChartHover(pointerTrial(event), { x: event.clientX, y: event.clientY });
  });
  svg.addEventListener('pointerleave', () => setChartHover(null));
  svg.addEventListener('blur', () => setChartHover(null));
  // The same readout from the keyboard: the arrow keys walk the trials.
  svg.addEventListener('keydown', (event) => {
    const data = trialChart.data;
    const panel = trialChart.panels[key];
    if (!data || !panel || !data.trials.length) return;
    if (event.key === 'Escape') { setChartHover(null); return; }
    const move = { ArrowLeft: -1, ArrowRight: 1, Home: -Infinity, End: Infinity }[event.key];
    if (move === undefined) return;
    event.preventDefault();
    const current = data.trials.findIndex((trial) => trial.trial === trialChart.hover);
    const index = current < 0 ? data.trials.length - 1 : Math.min(data.trials.length - 1, Math.max(0, current + move));
    const trial = data.trials[index];
    const frame = svg.getBoundingClientRect();
    const scale = frame.width / svg.viewBox.baseVal.width || 1;
    const [x, y] = panel.position(trial);
    setChartHover(trial, { x: frame.left + x * scale, y: frame.top + y * scale });
  });
}

function renderTrialChart() {
  const section = $('#trialChart');
  const job = state.jobs.find((entry) => entry.id === state.selectedId);
  // A re-export restores one trial of another job's search and runs none itself.
  section.hidden = !job || Boolean(job.request.reexport_source);
  if (section.hidden) return;

  const data = trialChart.jobId === job.id ? trialChart.data : null;
  const body = $('#trialChartBody');
  body.hidden = trialChart.collapsed;
  $('#trialChartToggle').textContent = t(trialChart.collapsed ? 'chartShow' : 'chartHide');
  $('#trialChartToggle').setAttribute('aria-expanded', String(!trialChart.collapsed));
  $('#trialTableToggle').hidden = trialChart.collapsed || !data || !data.trials.length;
  $('#trialTooltip').hidden = true;
  trialChart.panels = {};
  if (trialChart.collapsed || !data) trialChart.hover = null;

  const empty = $('#trialChartEmpty');
  const content = $('#trialChartContent');
  if (!data || !data.trials.length) {
    content.hidden = true;
    $('#trialChartSummary').textContent = '';
    // Nothing to say while the first answer for this job is on its way.
    empty.hidden = !data;
    empty.textContent = ['queued', 'running'].includes(job.status) ? t('chartEmptyRunning') : t('chartEmptyDone');
    return;
  }
  empty.hidden = true;
  content.hidden = false;
  renderChartStats(data);
  renderChartTable(data);
  if (trialChart.collapsed) return;
  renderChartLegend(data);
  // Not laid out (another page of the app is showing): drawn once it is.
  const plots = $('#trialPlots');
  if (!plots.clientWidth) return;
  // Side by side only where both columns stay wide enough to read.
  const stackedPlots = plots.clientWidth < 620;
  plots.classList.toggle('stacked', stackedPlots);

  const scales = chartScales(data);
  const limit = chartRefusalLimit(data);
  const references = [];
  if (data.baseline) references.push({ value: data.baseline.refusals, label: String(data.baseline.refusals), className: 'chart-baseline' });
  if (limit !== null) references.push({ value: limit, label: formatCount(limit), className: 'chart-limit' });
  // On the KL axis the limit is where its exponent is, like the trials.
  const klLimit = chartKlLimit(data);
  const klLimitAt = klLimit === null ? null : scales.klExponent(klLimit);
  drawTimePlot('refusals', data, scales, {
    height: 180, trialLabels: false, startupLabel: true, references, limit,
    value: (trial) => trial.refusals,
    scale: (bounds) => chartLinear(0, scales.denominator, bounds.bottom, bounds.top),
    ticks: scales.refusalTicks.map((value) => ({ value, label: String(value) })),
  });
  drawTimePlot('kl', data, scales, {
    height: 190, trialLabels: true, startupLabel: false, limit: klLimitAt,
    references: klLimit === null ? [] : [{ value: klLimitAt, label: formatKlLimit(klLimit), className: 'chart-limit' }],
    value: (trial) => scales.klExponent(trial.kl),
    scale: (bounds) => chartLinear(scales.klLow, scales.klHigh, bounds.bottom, bounds.top),
    ticks: scales.klTicks.map((tick) => ({ value: Math.log10(tick.value), label: tick.label })),
  });
  // Beside the other two it is as tall as both, caption and gap included.
  const caption = $(CHART_PLOTS.tradeoff).previousElementSibling.offsetHeight + 12;
  drawTradeoffPlot(data, scales, stackedPlots ? 280 : Math.max(260, plots.firstElementChild.clientHeight - caption));

  const summary = t('chartSummary', { completed: data.completed, total: Math.max(data.total, data.completed) });
  Object.keys(CHART_PLOTS).forEach((key) => $(CHART_PLOTS[key]).setAttribute('aria-label', `${$(CHART_PLOTS[key]).previousElementSibling.textContent}. ${summary}`));
  // The readout stays through a redraw: a running job is redrawn while it is being read.
  const hovered = data.trials.find((trial) => trial.trial === trialChart.hover);
  if (hovered) setChartHover(hovered, trialChart.anchor);
}

// Called on every tick of the page's poller and when a job is selected.
async function refreshTrialChart(force = false) {
  const job = state.jobs.find((entry) => entry.id === state.selectedId);
  if (!job || job.request.reexport_source) { renderTrialChart(); return; }
  const active = ['queued', 'running'].includes(job.status);
  const due = trialChart.jobId !== job.id || trialChart.fetchedStatus !== job.status
    // A running job is asked again once its log has grown, and not more often than a trial can finish.
    || (active && state.logOffset !== trialChart.fetchedOffset && Date.now() - trialChart.fetchedAt >= CHART_REFRESH_MS);
  if (!force && !due) return;
  if (trialChart.jobId !== job.id) {
    // Another job's trials must not show under this job's name while its own are fetched.
    trialChart.jobId = job.id; trialChart.data = null; trialChart.hover = null;
    renderTrialChart();
  }
  const request = ++trialChart.request;
  trialChart.fetchedAt = Date.now(); trialChart.fetchedOffset = state.logOffset; trialChart.fetchedStatus = job.status;
  try {
    const data = await api(`/api/jobs/${job.id}/trial-history`);
    // The selection can change while the answer is on its way.
    if (request !== trialChart.request || state.selectedId !== job.id) return;
    trialChart.data = data;
    renderTrialChart();
  } catch (_) { /* The chart keeps what it shows; the next tick asks again. */ trialChart.fetchedStatus = null; }
}

// Called once by app.js: its helpers ($, t, api, state) exist by then.
function initTrialChart() {
  $('#trialChartToggle').addEventListener('click', () => {
    trialChart.collapsed = !trialChart.collapsed;
    localStorage.setItem('heretic-trial-chart', trialChart.collapsed ? 'collapsed' : 'open');
    renderTrialChart();
  });
  $('#trialTableToggle').addEventListener('click', () => {
    trialChart.tableOpen = !trialChart.tableOpen;
    renderChartTable(trialChart.data);
  });
  Object.keys(CHART_PLOTS).forEach(bindChartPlot);
  // The plots are drawn at the size they are shown at: again when that changes,
  // and when the page they are on comes into view.
  let width = 0;
  new ResizeObserver(() => {
    const now = $('#trialPlots').clientWidth;
    if (now && now !== width) renderTrialChart();
    width = now;
  }).observe($('#trialPlots'));
}
