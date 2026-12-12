/* Small dependency-free client for the authenticated workspace API. */
const state = {
  token: localStorage.getItem('pg-token'),
  workspace: null,
  metrics: null,
  activeModel: null,
  lastPredictionId: null,
  charts: {},
  authMode: 'login',
  history: []
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const api = async (path, options = {}) => {
  const headers = new Headers(options.headers || {});
  if (state.token) headers.set('Authorization', `Bearer ${state.token}`);
  if (options.body && !(options.body instanceof FormData)) headers.set('Content-Type', 'application/json');
  const response = await fetch(path.startsWith('/api') ? path : `/api${path}`, { ...options, headers });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try { const data = await response.json(); message = data.detail || message; } catch (_) { /* use status */ }
    if (response.status === 401 && state.token) signOut();
    throw new Error(message);
  }
  return response;
};

function uploadForm(path, formData, onProgress, responseType = 'json') {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open('POST', path.startsWith('/api') ? path : `/api${path}`);
    request.timeout = 15 * 60 * 1000;
    request.responseType = responseType === 'blob' ? 'blob' : 'text';
    if (state.token) request.setRequestHeader('Authorization', `Bearer ${state.token}`);
    request.upload.addEventListener('progress', (event) => {
      if (event.lengthComputable) onProgress?.(Math.round((event.loaded / event.total) * 100));
    });
    request.addEventListener('load', async () => {
      if (request.status >= 200 && request.status < 300) {
        try {
          resolve({
            data: responseType === 'blob' ? request.response : JSON.parse(request.responseText),
            getHeader: (name) => request.getResponseHeader(name)
          });
        } catch (error) {
          reject(new Error(`The server returned an invalid ${responseType} response.`));
        }
        return;
      }
      let detail = `Upload failed (${request.status})`;
      try {
        const body = responseType === 'blob' ? await request.response.text() : request.responseText;
        const payload = JSON.parse(body);
        detail = typeof payload.detail === 'string' ? payload.detail : JSON.stringify(payload.detail || payload);
      } catch (_) { /* use the HTTP status when the server response is not JSON */ }
      if (request.status === 401 && state.token) signOut();
      reject(new Error(detail));
    });
    request.addEventListener('error', () => reject(new Error('Upload failed because the network connection was interrupted.')));
    request.addEventListener('timeout', () => reject(new Error('Upload timed out. Try a smaller file or check the server.')));
    request.send(formData);
  });
}

function validateUpload(file) {
  const extension = file.name.split('.').pop().toLowerCase();
  if (!['csv', 'xlsx'].includes(extension)) {
    return 'Choose a CSV (.csv) or Excel workbook (.xlsx). Uploaded .pkl/.joblib model files are rejected because loading untrusted pickle files can execute code.';
  }
  if (file.size > MAX_UPLOAD_BYTES) return 'Files must be 25 MB or smaller.';
  if (!file.size) return 'The selected file is empty.';
  return '';
}

function showToast(message, error = false) {
  const toast = $('#toast');
  toast.textContent = message;
  toast.style.borderColor = error ? 'var(--red)' : 'var(--green)';
  toast.classList.add('show');
  window.setTimeout(() => toast.classList.remove('show'), 3300);
}

function setMessage(element, message, kind = '') {
  element.textContent = message;
  element.className = `form-message ${kind}`;
}

function percent(value, digits = 1) {
  return value == null || !Number.isFinite(Number(value)) ? '—' : `${(Number(value) * 100).toFixed(digits)}%`;
}

function setBusy(button, busy, label) {
  button.disabled = busy;
  if (busy) {
    button.dataset.originalText = button.innerHTML;
    button.innerHTML = `<span class="spinner"></span>${label}`;
  } else if (button.dataset.originalText) {
    button.innerHTML = button.dataset.originalText;
  }
}

async function authenticate(event) {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const message = $('#auth-message');
  const button = $('#auth-submit');
  setBusy(button, true, state.authMode === 'login' ? 'Signing in…' : 'Creating workspace…');
  setMessage(message, '');
  try {
    const response = await api(`/workspaces/${state.authMode === 'login' ? 'login' : 'register'}`, {
      method: 'POST',
      body: JSON.stringify({ name: form.get('name'), password: form.get('password') })
    });
    const data = await response.json();
    state.token = data.access_token;
    localStorage.setItem('pg-token', state.token);
    await loadWorkspace();
  } catch (error) {
    setMessage(message, error.message, 'error');
  } finally { setBusy(button, false); }
}

function signOut() {
  localStorage.removeItem('pg-token');
  state.token = null;
  state.workspace = null;
  state.metrics = null;
  state.activeModel = null;
  state.history = [];
  renderUploadPreview(null);
  $('#batch-result').classList.add('hidden');
  $('#dashboard-view').classList.add('hidden');
  $('#auth-view').classList.remove('hidden');
  $('#signout-button').classList.add('hidden');
  $('#assistant-toggle').classList.add('hidden');
  $('#assistant-panel').classList.add('hidden');
  $('#workspace-label').textContent = 'No workspace';
}

async function loadWorkspace() {
  if (!state.token) return;
  try {
    const response = await api('/me');
    state.workspace = await response.json();
    $('#workspace-label').textContent = state.workspace.name;
    $('#auth-view').classList.add('hidden');
    $('#dashboard-view').classList.remove('hidden');
    $('#signout-button').classList.remove('hidden');
    $('#assistant-toggle').classList.remove('hidden');
    $('#welcome-subtitle').textContent = `Your dedicated model and live equipment risk · ${state.workspace.name}`;
    await loadMetrics();
    await Promise.all([loadHistory(), loadTrainingDataset()]);
  } catch (error) {
    if (state.token) showToast(error.message, true);
  }
}

async function loadMetrics() {
  try {
    const response = await api('/metrics');
    state.metrics = await response.json();
    const available = state.metrics.available_models
      || state.metrics.comparison.map((row) => row.display_name || row.name);
    const storageKey = `pg-active-model:${state.workspace.id}`;
    const preferred = state.activeModel
      || localStorage.getItem(storageKey)
      || state.metrics.active_model
      || state.metrics.best_model.display_name
      || state.metrics.best_model.name;
    state.activeModel = available.includes(preferred)
      ? preferred
      : available[0] || null;
    if (state.activeModel) localStorage.setItem(storageKey, state.activeModel);
    renderModelState();
  } catch (error) {
    if (error.message.includes('Train your model first')) {
      state.metrics = null;
      renderModelState();
    } else throw error;
  }
}

function selectedModelMetrics() {
  return state.metrics?.comparison.find((row) =>
    row.display_name === state.activeModel || row.name === state.activeModel
  ) || state.metrics?.best_model;
}

function selectActiveModel(modelName) {
  const available = state.metrics?.available_models
    || state.metrics?.comparison.map((row) => row.display_name || row.name)
    || [];
  if (!available.includes(modelName)) {
    showToast('This workspace does not have a saved estimator for that model. Retrain it first.', true);
    return;
  }
  if (modelName === state.activeModel) return;
  state.activeModel = modelName;
  if (state.workspace) {
    localStorage.setItem(`pg-active-model:${state.workspace.id}`, modelName);
  }
  state.lastPredictionId = null;
  $('#prediction-feedback').classList.add('hidden');
  renderPerformance();
  renderInsights();
  simulateWhatIf();
  recommendThreshold();
}

function setModelViews(hasModel) {
  $('#no-model-predict').classList.toggle('hidden', hasModel);
  $('#no-model-performance').classList.toggle('hidden', hasModel);
  $('#prediction-content').classList.toggle('hidden', !hasModel);
  $('#what-if-panel').classList.toggle('hidden', !hasModel);
  $('#performance-content').classList.toggle('hidden', !hasModel);
  $('#insights-content').classList.toggle('hidden', !hasModel);
}

function renderModelState() {
  const hasModel = Boolean(state.metrics);
  setModelViews(hasModel);
  if (!hasModel) return;
  renderSensorControls();
  renderPerformance();
  renderInsights();
}

function buildControl(spec) {
  const id = btoa(unescape(encodeURIComponent(spec.name))).replace(/[^a-zA-Z0-9]/g, '');
  const defaultValue = sensorDefault(spec);
  const wrapper = document.createElement('div');
  wrapper.className = 'sensor-control';
  const label = document.createElement('label');
  label.htmlFor = `${id}-value`;
  const isMachineType = ['type', 'machine type'].includes(spec.name.toLowerCase())
    && ['L', 'M', 'H'].every((value) => spec.choices?.includes(value));
  label.innerHTML = `<span>${escapeHtml(isMachineType ? 'MACHINE TYPE' : formatFeatureLabel(spec.name))}</span><span class="sensor-current" data-name="${escapeHtml(spec.name)}"></span>`;
  wrapper.appendChild(label);
  if (isMachineType) {
    const selector = document.createElement('div');
    selector.className = 'machine-type-options';
    selector.setAttribute('role', 'group');
    selector.setAttribute('aria-label', 'Machine type');
    const selected = document.createElement('input');
    selected.type = 'hidden';
    selected.id = `${id}-value`;
    selected.dataset.sensorName = spec.name;
    selected.value = defaultValue;
    selector.appendChild(selected);
    for (const [value, description] of [['L', 'LOW'], ['M', 'MEDIUM'], ['H', 'HIGH']]) {
      if (!spec.choices.includes(value)) continue;
      const button = document.createElement('button');
      button.type = 'button';
      button.className = `machine-type-option${value === defaultValue ? ' active' : ''}`;
      button.dataset.machineType = value;
      button.setAttribute('aria-pressed', String(value === defaultValue));
      button.textContent = `${value} - ${description}`;
      button.addEventListener('click', () => {
        selected.value = value;
        selector.querySelectorAll('.machine-type-option').forEach((option) => {
          const active = option.dataset.machineType === value;
          option.classList.toggle('active', active);
          option.setAttribute('aria-pressed', String(active));
        });
        updateCurrentValue(spec.name, value, wrapper);
        simulateWhatIf();
      });
      selector.appendChild(button);
    }
    wrapper.appendChild(selector);
  } else if (spec.type === 'category') {
    const select = document.createElement('select');
    select.id = `${id}-value`;
    select.dataset.sensorName = spec.name;
    for (const choice of spec.choices) {
      const option = document.createElement('option');
      option.value = choice;
      option.textContent = choice;
      option.selected = choice === defaultValue;
      select.appendChild(option);
    }
    select.addEventListener('change', simulateWhatIf);
    wrapper.appendChild(select);
  } else {
    const controlRow = document.createElement('div');
    controlRow.className = 'sensor-control-row';
    const range = document.createElement('input');
    range.type = 'range';
    range.id = `${id}-range`;
    range.min = spec.min;
    range.max = spec.max;
    range.step = spec.step;
    range.value = defaultValue;
    range.dataset.sensorName = spec.name;
    const number = document.createElement('input');
    number.type = 'number';
    number.id = `${id}-value`;
    number.min = spec.min;
    number.max = spec.max;
    number.step = spec.step;
    number.value = defaultValue;
    number.dataset.sensorName = spec.name;
    range.addEventListener('input', () => {
      number.value = range.value;
      updateCurrentValue(spec.name, range.value, wrapper);
      simulateWhatIf();
    });
    number.addEventListener('input', () => {
      range.value = number.value;
      updateCurrentValue(spec.name, number.value, wrapper);
      simulateWhatIf();
    });
    controlRow.append(range, number);
    wrapper.appendChild(controlRow);
    const caption = document.createElement('small');
    caption.className = 'range-caption';
    const unit = String(spec.name).match(/\[([^\]]+)\]/)?.[1];
    caption.textContent = `Range: ${formatNumber(spec.min)} – ${formatNumber(spec.max)}${unit ? ` ${unit.toUpperCase()}` : ''}`;
    wrapper.appendChild(caption);
  }
  return wrapper;
}

function formatFeatureLabel(name) {
  return name.replace(/\b[a-z]/g, (letter) => letter.toUpperCase())
    .replace(/\[([^\]]+)\]/g, (_, unit) => `[${unit.toUpperCase()}]`);
}

function sensorDefault(spec) {
  const choices = Array.isArray(spec.choices) ? spec.choices : [];
  if (spec.type === 'number') {
    const min = Number(spec.min);
    const max = Number(spec.max);
    const fallback = Number.isFinite(min) && Number.isFinite(max)
      ? min + (max - min) / 2
      : 0;
    const requested = spec.default == null || String(spec.default).trim() === ''
      ? fallback
      : Number(spec.default);
    const value = Number.isFinite(requested) ? requested : fallback;
    return String(Number.isFinite(min) && Number.isFinite(max)
      ? Math.min(max, Math.max(min, value))
      : value);
  }
  if (spec.default != null && choices.includes(String(spec.default))) return String(spec.default);
  if (['type', 'machine type'].includes(String(spec.name).toLowerCase()) && choices.includes('M')) return 'M';
  return String(choices[0] ?? spec.default ?? '');
}

function formatNumber(value) {
  return new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(Number(value));
}

function updateCurrentValue(name, value, root = document) {
  const label = [...root.querySelectorAll('.sensor-current')].find((node) => node.dataset.name === name);
  if (label) label.textContent = value;
}

function renderSensorControls() {
  const specs = state.metrics.input_features;
  $('#sensor-inputs').replaceChildren(...specs.map((spec) => buildControl(spec)));
  specs.forEach((spec) => {
    updateCurrentValue(spec.name, sensorDefault(spec), $('#sensor-inputs'));
  });
  simulateWhatIf();
}

function setSensorDefaults(container, specs) {
  for (const spec of specs) {
    const controls = [...container.querySelectorAll('[data-sensor-name]')]
      .filter((input) => input.dataset.sensorName === spec.name);
    const value = sensorDefault(spec);
    for (const input of controls) input.value = value;
    [...container.querySelectorAll('.sensor-current')]
      .filter((label) => label.dataset.name === spec.name)
      .forEach((label) => { label.textContent = value; });
    const machineType = container.querySelector('[aria-label="Machine type"]');
    if (machineType && ['type', 'machine type'].includes(spec.name.toLowerCase())) {
      machineType.querySelectorAll('.machine-type-option').forEach((button) => {
        const active = button.dataset.machineType === value;
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
      });
    }
  }
}

function clearPredictionResult() {
  state.lastPredictionId = null;
  $('#prediction-details').classList.add('hidden');
  $('#prediction-feedback').classList.add('hidden');
  $('#main-assessment').replaceChildren();
  $('#main-assessment').classList.add('hidden');
  $('#risk-badge').textContent = 'Awaiting prediction';
  $('#risk-badge').className = 'risk-badge neutral';
  $('#risk-value').textContent = '--%';
  $('#risk-value').style.color = '';
  $('#risk-gauge').style.setProperty('--angle', '0deg');
  $('#risk-gauge').style.setProperty('--gauge-color', 'var(--green)');
  $('#risk-gauge').setAttribute('aria-valuenow', '0');
  $('#risk-summary').textContent = "Make a prediction to see the machine's failure probability.";
}

function resetSensorInputs() {
  const specs = state.metrics?.input_features || [];
  setSensorDefaults($('#sensor-inputs'), specs);
  clearPredictionResult();
  simulateWhatIf();
}

function readSensors(container) {
  const values = {};
  const specs = state.metrics?.input_features || [];
  if (!specs.length) throw new Error('No sensor controls are available. Reload the workspace or train a model first.');
  const missing = [];
  for (const spec of specs) {
    const controls = [...container.querySelectorAll('[data-sensor-name]')]
      .filter((input) => input.dataset.sensorName === spec.name);
    const input = controls.find((candidate) => candidate.id.endsWith('-value')) || controls[0];
    if (!input || input.value == null || String(input.value).trim() === '') {
      missing.push(spec.name);
      continue;
    }
    if (spec.type === 'number') {
      const value = Number(input.value);
      if (!Number.isFinite(value)) {
        missing.push(spec.name);
        continue;
      }
      values[spec.name] = value;
    } else {
      values[spec.name] = String(input.value).trim();
    }
  }
  if (missing.length) throw new Error(`Enter a valid value for: ${missing.join(', ')}.`);
  return values;
}

async function submitPrediction(event) {
  event.preventDefault();
  const button = $('#predict-button');
  setBusy(button, true, 'Assessing…');
  try {
    const response = await api('/predict', {
      method: 'POST',
      body: JSON.stringify({
        values: readSensors($('#sensor-inputs')),
        model_name: state.activeModel,
        record_history: true
      })
    });
    const result = await response.json();
    state.lastPredictionId = result.id;
    renderPrediction(result, true);
    $('#prediction-feedback').classList.remove('hidden');
    $('#actual-outcome').value = '';
    $('#feedback-status').textContent = 'Submit actual outcome when known.';
    await loadHistory();
  } catch (error) { showToast(error.message, true); }
  finally { setBusy(button, false); }
}

function renderPrediction(result, recorded = true) {
  const risk = Math.max(0, Math.min(1, Number(result.failure_probability)));
  const color = result.risk_level === 'High' ? 'var(--red)' : result.risk_level === 'Medium' ? 'var(--yellow)' : 'var(--green)';
  $('#risk-gauge').style.setProperty('--gauge-color', color);
  $('#risk-gauge').setAttribute('aria-valuenow', String((risk * 100).toFixed(1)));
  $('#risk-gauge').style.setProperty('--angle', `${risk * 180}deg`);
  $('#risk-value').textContent = percent(risk);
  $('#risk-value').style.color = color;
  $('#risk-badge').textContent = `${result.risk_level} risk`;
  $('#risk-badge').className = `risk-badge ${result.risk_level.toLowerCase()}`;
  $('#risk-summary').textContent = result.predicted_failure
    ? `Failure risk detected · ${result.predicted_failure_type}`
    : `No failure predicted · ${result.predicted_failure_type} is the closest risk signal`;
  renderAssessment($('#main-assessment'), result.model_assessment);
  $('#main-assessment').classList.remove('hidden');
  $('#prediction-details').classList.remove('hidden');
  $('#prediction-title').textContent = result.predicted_failure
    ? `${result.model_name} · ${result.predicted_failure_type} risk flagged`
    : `${result.model_name} · No failure flagged at this threshold`;
  $('#prediction-decision').textContent = result.predicted_failure ? 'Failure risk' : 'No failure flagged';
  $('#prediction-decision').className = result.predicted_failure ? 'prediction-alert' : 'prediction-safe';
  $('#prediction-probability').textContent = percent(risk);
  $('#prediction-failure-type').textContent = result.predicted_failure_type;
  const assessment = result.model_assessment;
  $('#prediction-confidence').textContent = percent(assessment?.class_confidence);
  $('#prediction-margin').textContent = percent(assessment?.decision_margin);
  $('#prediction-quality').textContent = `${assessment?.signal_strength || '—'} / ${assessment?.reliability || '—'}`;
  $('#prediction-threshold').textContent = `Decision threshold ${percent(result.threshold)}`;
  $('#prediction-explanation').textContent = result.predicted_failure
    ? `The estimated failure probability is ${percent(risk)}, above this workspace model's ${percent(result.threshold)} decision threshold. The failure-type hint is rule-based and should be confirmed by inspection.`
    : `The estimated failure probability is ${percent(risk)}, below this workspace model's ${percent(result.threshold)} decision threshold. This is a risk estimate, not a guarantee of safe operation.`;
  $('#recommendation-text').textContent = result.maintenance_recommendation;
  $('#why-risk').classList.remove('hidden');
  $('#factor-list').replaceChildren(...result.top_factors.map((item) => {
    const row = document.createElement('div');
    row.className = 'factor-row';
    row.innerHTML = `<span>${escapeHtml(item.factor)}</span><span>${item.direction} · ${Math.abs(Number(item.impact) * 100).toFixed(1)} pp</span>`;
    return row;
  }));
  state.lastPredictionId = recorded ? result.id : null;
  $('#prediction-feedback').classList.toggle('hidden', !recorded);
}

function renderAssessment(container, assessment) {
  container.replaceChildren();
  if (!assessment) return;
  const entries = [
    ['Signal', assessment.signal_strength, assessment.signal_strength === 'Strong'],
    ['Reliability', assessment.reliability, assessment.reliability === 'Good'],
    ['Class confidence · uncalibrated', percent(assessment.class_confidence), assessment.class_confidence >= 0.8],
    ['Margin', percent(assessment.decision_margin), assessment.decision_margin >= 0.2],
    ['Model ROC-AUC', percent(assessment.validation?.roc_auc), assessment.validation?.roc_auc >= 0.8],
    ['CV Recall', percent(assessment.validation?.cv_recall), assessment.validation?.cv_recall >= 0.7]
  ];
  for (const [label, value, good] of entries) {
    const chip = document.createElement('span');
    chip.className = `assessment-chip ${good ? 'good' : 'caution'}`;
    chip.textContent = `${label}: ${value || '—'}`;
    container.appendChild(chip);
  }
}

let whatIfTimer;
let whatIfRequestId = 0;

async function simulateWhatIf() {
  clearTimeout(whatIfTimer);
  if (!state.metrics || !$('#sensor-inputs').querySelector('[data-sensor-name]')) return;
  const requestId = ++whatIfRequestId;
  whatIfTimer = setTimeout(async () => {
    $('#what-if-prediction').setAttribute('aria-busy', 'true');
    $('#what-if-note').textContent = 'Recalculating with the workspace model…';
    try {
      const response = await api('/predict', {
        method: 'POST',
        body: JSON.stringify({
          values: readSensors($('#sensor-inputs')),
          model_name: state.activeModel,
          record_history: false
        })
      });
      const data = await response.json();
      if (requestId !== whatIfRequestId) return;
      const probability = Number(data.failure_probability);
      const threshold = Number(data.threshold);
      const assessment = data.model_assessment;
      const safeMargin = threshold > 0 && probability < threshold
        ? (threshold - probability) / threshold
        : 0;
      const thresholdExceedance = probability > threshold && threshold < 1
        ? (probability - threshold) / (1 - threshold)
        : 0;
      $('#what-if-decision').textContent = data.predicted_failure
        ? `Failure risk detected · ${data.risk_level} risk`
        : 'No failure at threshold';
      $('#what-if-decision').className = data.predicted_failure ? 'risk' : 'safe';
      $('#what-if-risk').textContent = percent(probability);
      $('#what-if-risk').className = `what-if-risk ${data.predicted_failure ? 'risk' : 'safe'}`;
      $('#what-if-indicator').className = `what-if-indicator ${data.predicted_failure ? 'risk' : 'safe'}`;
      renderWhatIfMetric('risk', probability, !data.predicted_failure);
      renderWhatIfMetric('margin', safeMargin, safeMargin > 0);
      renderWhatIfMetric('exceedance', thresholdExceedance, thresholdExceedance === 0);
      renderWhatIfMetric(
        'reliability',
        assessment?.validation?.roc_auc,
        assessment?.reliability === 'Good'
      );
      $('#what-if-note').textContent =
        `${assessment?.threshold_status || ''} ${assessment?.reliability_note || ''} ` +
        `Class confidence is uncalibrated: ${percent(assessment?.class_confidence)}.`;
      renderPrediction(data, false);
    } catch (error) {
      if (requestId !== whatIfRequestId) return;
      $('#what-if-risk').textContent = '—';
      $('#what-if-risk').className = 'what-if-risk';
      $('#what-if-indicator').className = 'what-if-indicator';
      $('#what-if-decision').textContent = 'Prediction unavailable';
      $('#what-if-decision').className = '';
      $('#what-if-note').textContent = error.message;
      for (const name of ['risk', 'margin', 'exceedance', 'reliability']) {
        const metric = $(`#what-if-${name}-metric`);
        const bar = $(`#what-if-${name}-bar`);
        metric.classList.remove('good', 'risk');
        $(`#what-if-${name}-value`).textContent = '—';
        bar.style.width = '0%';
        bar.setAttribute('aria-valuenow', '0');
      }
    }
    finally {
      if (requestId === whatIfRequestId) {
        $('#what-if-prediction').setAttribute('aria-busy', 'false');
      }
    }
  }, 350);
}

function renderWhatIfMetric(name, value, isGood) {
  const numeric = Number(value);
  const percentage = Number.isFinite(numeric)
    ? Math.max(0, Math.min(100, numeric * 100))
    : 0;
  const metric = $(`#what-if-${name}-metric`);
  const bar = $(`#what-if-${name}-bar`);
  metric.classList.toggle('good', Boolean(isGood));
  metric.classList.toggle('risk', !isGood);
  $(`#what-if-${name}-value`).textContent = percent(value);
  bar.style.width = `${percentage}%`;
  bar.setAttribute('aria-valuenow', percentage.toFixed(1));
}

function chartOptions(yLabel, xLabel) {
  const light = document.documentElement.dataset.theme === 'light';
  const label = light ? '#53657a' : '#9aacc0';
  const grid = light ? '#e5ebf1' : '#25364a';
  return {
    responsive: true, maintainAspectRatio: false,
    plugins: { legend: { labels: { color: label, boxWidth: 10, font: { size: 10 } } } },
    scales: {
      x: { title: { display: true, text: xLabel, color: label }, ticks: { color: label, maxTicksLimit: 7 }, grid: { color: grid } },
      y: { title: { display: true, text: yLabel, color: label }, ticks: { color: label }, grid: { color: grid }, min: 0, max: 1 }
    }
  };
}

function createChart(id, config) {
  if (state.charts[id]) {
    state.charts[id].destroy();
    delete state.charts[id];
  }
  let canvas = document.getElementById(id);
  if (!(canvas instanceof HTMLCanvasElement)) {
    const replacement = document.createElement('canvas');
    replacement.id = id;
    canvas?.replaceWith(replacement);
    canvas = replacement;
  }
  clearChartNotice(id);
  if (window.Chart) {
    canvas.hidden = false;
    state.charts[id] = new Chart(canvas, config);
  } else if (config.type === 'line') {
    canvas.replaceWith(createSvgLineChart(id, config));
  } else {
    showChartNotice(id, 'The chart library did not load, so this chart is unavailable.');
  }
}

function svgElement(name, attributes = {}) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, String(value));
  return element;
}

function createSvgLineChart(id, config) {
  const width = 640;
  const height = 280;
  const margin = { top: 34, right: 16, bottom: 45, left: 48 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const xScale = config.options?.scales?.x || {};
  const yScale = config.options?.scales?.y || {};
  const xMin = Number.isFinite(Number(xScale.min)) ? Number(xScale.min) : 0;
  const xMax = Number.isFinite(Number(xScale.max)) ? Number(xScale.max) : 1;
  const yMin = Number.isFinite(Number(yScale.min)) ? Number(yScale.min) : 0;
  const yMax = Number.isFinite(Number(yScale.max)) ? Number(yScale.max) : 1;
  const svg = svgElement('svg', {
    id,
    class: 'chart-fallback',
    viewBox: `0 0 ${width} ${height}`,
    role: 'img',
    'aria-label': config.data.datasets.map((dataset) => dataset.label).join(', ')
  });
  const xPosition = (value) => margin.left + ((value - xMin) / (xMax - xMin)) * plotWidth;
  const yPosition = (value) => margin.top + (1 - (value - yMin) / (yMax - yMin)) * plotHeight;
  for (let tick = 0; tick <= 4; tick += 1) {
    const fraction = tick / 4;
    const x = margin.left + fraction * plotWidth;
    const y = margin.top + fraction * plotHeight;
    svg.appendChild(svgElement('line', { x1: x, y1: margin.top, x2: x, y2: margin.top + plotHeight, class: 'chart-grid-line' }));
    svg.appendChild(svgElement('line', { x1: margin.left, y1: y, x2: margin.left + plotWidth, y2: y, class: 'chart-grid-line' }));
    const xTick = svgElement('text', { x, y: margin.top + plotHeight + 16, 'text-anchor': 'middle' });
    xTick.textContent = (xMin + fraction * (xMax - xMin)).toFixed(1);
    svg.appendChild(xTick);
    const yTick = svgElement('text', { x: margin.left - 8, y: y + 3, 'text-anchor': 'end' });
    yTick.textContent = (yMax - fraction * (yMax - yMin)).toFixed(1);
    svg.appendChild(yTick);
  }
  config.data.datasets.forEach((dataset, datasetIndex) => {
    const source = Array.isArray(dataset.data) ? dataset.data : [];
    const points = source.map((point, index) => {
      if (point && typeof point === 'object') return { x: Number(point.x), y: Number(point.y) };
      return { x: source.length > 1 ? index / (source.length - 1) : 0.5, y: Number(point) };
    }).filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
    if (!points.length) return;
    const path = svgElement('path', {
      d: points.map((point, index) =>
        `${index ? 'L' : 'M'} ${xPosition(point.x)} ${yPosition(point.y)}`
      ).join(' '),
      fill: 'none',
      stroke: dataset.borderColor || '#57d6a1',
      'stroke-width': 2.5,
      'stroke-dasharray': dataset.borderDash?.join(' ') || ''
    });
    svg.appendChild(path);
    const legendX = margin.left + datasetIndex * 170;
    svg.appendChild(svgElement('line', {
      x1: legendX, y1: 15, x2: legendX + 16, y2: 15,
      stroke: dataset.borderColor || '#57d6a1',
      'stroke-width': 2.5,
      'stroke-dasharray': dataset.borderDash?.join(' ') || ''
    }));
    const legend = svgElement('text', { x: legendX + 21, y: 18 });
    legend.textContent = dataset.label || `Series ${datasetIndex + 1}`;
    svg.appendChild(legend);
  });
  const xTitle = svgElement('text', {
    x: margin.left + plotWidth / 2,
    y: height - 5,
    'text-anchor': 'middle',
    class: 'chart-axis-title'
  });
  xTitle.textContent = xScale.title?.text || '';
  svg.appendChild(xTitle);
  const yTitle = svgElement('text', {
    x: 12,
    y: margin.top + plotHeight / 2,
    transform: `rotate(-90 12 ${margin.top + plotHeight / 2})`,
    'text-anchor': 'middle',
    class: 'chart-axis-title'
  });
  yTitle.textContent = yScale.title?.text || '';
  svg.appendChild(yTitle);
  return svg;
}

function showChartNotice(id, message) {
  const chart = document.getElementById(id);
  if (!chart) return;
  chart.hidden = true;
  let notice = document.getElementById(`${id}-notice`);
  if (!notice) {
    notice = document.createElement('p');
    notice.id = `${id}-notice`;
    notice.className = 'chart-empty';
    chart.parentElement.appendChild(notice);
  }
  notice.textContent = message;
}

function clearChartNotice(id) {
  document.getElementById(`${id}-notice`)?.remove();
}

function renderPerformance() {
  const metrics = state.metrics;
  const selected = selectedModelMetrics();
  if (!metrics || !selected) return;
  $('#selected-model-name').textContent = displayModelName(selected);
  $('#selected-model-stats').innerHTML = [
    ['Recall', percent(selected.recall)], ['Precision', percent(selected.precision)],
    ['F1-score', percent(selected.f1)], ['ROC-AUC', percent(selected.roc_auc)]
  ].map(([label, value]) => `<div class="stat-card"><span>${label}</span><strong>${value}</strong><small>Workspace test set</small></div>`).join('');
  const available = new Set(metrics.available_models
    || metrics.comparison.map((row) => row.display_name || row.name));
  $('#comparison-body').innerHTML = metrics.comparison.map((row) => {
    const name = row.display_name || row.name;
    const isActive = name === state.activeModel;
    const isAvailable = available.has(name);
    return `<tr class="${row.selected ? 'selected-row ' : ''}${isActive ? 'active-model-row' : ''}" data-model-name="${escapeHtml(name)}"><td><button class="model-select-button" type="button" data-model-name="${escapeHtml(name)}" ${isAvailable ? '' : 'disabled'} title="${isAvailable ? 'Use this trained model' : 'Retrain this workspace to save this model'}">${escapeHtml(displayModelName(row))}</button>${row.selected ? ' <span class="best-star" aria-label="Best trained model">★</span>' : ''}${isActive ? ' <span class="active-model-label">Active</span>' : ''}</td><td>${percent(row.recall, 2)}</td><td>${percent(row.f1, 2)}</td><td>${percent(row.roc_auc, 2)}</td><td>${percent(row.precision, 2)}</td><td>${percent(row.cv_recall, 2)}</td></tr>`;
  }).join('');
  $('#comparison-body').querySelectorAll('tr[data-model-name]').forEach((row) => {
    row.addEventListener('click', () => selectActiveModel(row.dataset.modelName));
    row.addEventListener('keydown', (event) => {
      if (event.target === row && (event.key === 'Enter' || event.key === ' ')) {
        event.preventDefault();
        selectActiveModel(row.dataset.modelName);
      }
    });
    row.tabIndex = 0;
  });
  const matrix = validConfusionMatrix(selected.confusion_matrix)
    ? selected.confusion_matrix
    : null;
  $('#chart-interpretation').textContent = matrix
    ? `${displayModelName(selected)} catches ${percent(selected.recall)} of failures in this held-out test set; ` +
      `${percent(selected.precision)} of its failure alerts are correct. ROC-AUC is ${percent(selected.roc_auc)} ` +
      `(1.0 is perfect ranking; 0.5 is chance). At the selected model's threshold, it detected ${matrix[1][1]} ` +
      `failures, missed ${matrix[1][0]}, and raised ${matrix[0][1]} false alarms. ` +
      `Use the cost-aware threshold control in Train & insights if missed failures and false alarms have different costs.`
    : 'Confusion-matrix values are unavailable for this model. Retrain the workspace to regenerate held-out evaluation results.';
  $('#confusion-matrix').innerHTML = matrix
    ? `<span></span><span class="matrix-label">Predicted: No Failure</span><span class="matrix-label">Predicted: Failure</span><span class="matrix-label">Actual: No Failure</span><div class="matrix-cell good"><strong>${matrix[0][0]}</strong><span>True Negative</span></div><div class="matrix-cell bad"><strong>${matrix[0][1]}</strong><span>False Positive</span></div><span class="matrix-label">Actual: Failure</span><div class="matrix-cell bad"><strong>${matrix[1][0]}</strong><span>False Negative</span></div><div class="matrix-cell good"><strong>${matrix[1][1]}</strong><span>True Positive</span></div>`
    : '<span class="matrix-empty">Confusion-matrix values unavailable. Retrain this workspace to regenerate the test results.</span>';
  const rocPoints = curvePoints(selected.roc_curve, 'fpr', 'tpr');
  if (rocPoints.length >= 2) {
    const options = chartOptions('True positive rate', 'False positive rate');
    setProbabilityAxes(options, 'False positive rate', 'True positive rate');
    createChart('roc-chart', { type: 'line', data: { datasets: [
      { label: displayModelName(selected), data: rocPoints, borderColor: '#57d6a1', pointRadius: 0, borderWidth: 2, parsing: false },
      { label: 'Chance', data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: '#7c899a', borderDash: [5, 5], pointRadius: 0, parsing: false }
    ] }, options });
  } else {
    showChartNotice('roc-chart', 'ROC data is unavailable for this model. Retrain the workspace to regenerate the curve.');
  }
  const prPoints = curvePoints(selected.pr_curve, 'recall', 'precision');
  if (prPoints.length >= 2) {
    const options = chartOptions('Precision', 'Recall');
    setProbabilityAxes(options, 'Recall', 'Precision');
    createChart('pr-chart', { type: 'line', data: { datasets: [{
      label: displayModelName(selected), data: prPoints,
      borderColor: '#70a9ff', backgroundColor: 'rgba(112,169,255,.1)', pointRadius: 0, borderWidth: 2, fill: true, parsing: false
    }] }, options });
  } else {
    showChartNotice('pr-chart', 'Precision-recall data is unavailable for this model. Retrain the workspace to regenerate the curve.');
  }
  loadLiveMetrics();
}

function curvePoints(curve, xKey, yKey) {
  const x = curve?.[xKey];
  const y = curve?.[yKey];
  if (!Array.isArray(x) || !Array.isArray(y) || x.length !== y.length || x.length < 2) return [];
  return x.map((value, index) => ({ x: Number(value), y: Number(y[index]) }))
    .filter((point) =>
      Number.isFinite(point.x) && Number.isFinite(point.y)
      && point.x >= 0 && point.x <= 1 && point.y >= 0 && point.y <= 1
    );
}

function validConfusionMatrix(matrix) {
  return Array.isArray(matrix) && matrix.length === 2
    && matrix.every((row) => Array.isArray(row) && row.length === 2
      && row.every((value) => Number.isInteger(Number(value)) && Number(value) >= 0));
}

function setProbabilityAxes(options, xTitle, yTitle) {
  options.scales.x = {
    ...options.scales.x,
    type: 'linear',
    min: 0,
    max: 1,
    title: { ...options.scales.x.title, display: true, text: xTitle }
  };
  options.scales.y = {
    ...options.scales.y,
    min: 0,
    max: 1,
    title: { ...options.scales.y.title, display: true, text: yTitle }
  };
}

function displayModelName(model) {
  if (model.display_name) return model.display_name;
  const name = String(model.name || '');
  const classifier = name.toLowerCase().includes('logistic')
    ? 'LogReg'
    : name.toLowerCase().includes('random forest')
      ? 'RandomForest'
      : name.toLowerCase().includes('hist gradient')
        ? 'HistGradientBoosting'
        : 'XGBoost';
  const strategy = name.toLowerCase().includes('smote') ? 'SMOTE' : 'ClassWeight';
  return `${classifier}_${strategy}`;
}

async function loadLiveMetrics() {
  try {
    const query = state.activeModel ? `?model_name=${encodeURIComponent(state.activeModel)}` : '';
    const response = await api(`/live-metrics${query}`, { cache: 'no-store' });
    const data = await response.json();
    const feedbackCount = Number(data.feedback_count) || 0;
    $('#live-stats').innerHTML = [
      ['Live recall', percent(data.recall)], ['Live precision', percent(data.precision)], ['Live F1', percent(data.f1)]
    ].map(([label, value]) => `<div class="stat-card"><span>${label}</span><strong>${value}</strong><small>${feedbackCount} labeled outcomes</small></div>`).join('');
    $('#live-status-note').textContent = feedbackCount
      ? `Calculated from ${feedbackCount} actual outcome${feedbackCount === 1 ? '' : 's'} recorded for ${displayModelName({ name: state.activeModel, display_name: state.activeModel })}. Held-out test metrics are shown separately above.`
      : `No actual outcomes are recorded for ${state.activeModel ? displayModelName({ name: state.activeModel, display_name: state.activeModel }) : 'the active model'} yet. Record an outcome from a prediction or in History to calculate live metrics; held-out test results are shown separately above.`;
    $('#drift-alert').classList.toggle('hidden', !data.drift_alert);
    if (data.drift_alert) $('#drift-alert').textContent = `Recall has dropped below ${percent(data.recall_threshold)} across ${data.feedback_count} labeled predictions. Consider retraining.`;
    $('#trend-chart').hidden = feedbackCount === 0;
    $('#trend-empty').classList.toggle('hidden', feedbackCount > 0);
    if (feedbackCount === 0) {
      if (state.charts['trend-chart']) {
        state.charts['trend-chart'].destroy();
        delete state.charts['trend-chart'];
      }
      clearChartNotice('trend-chart');
      return;
    }
    const options = chartOptions('Recall', 'Feedback date');
    createChart('trend-chart', { type: 'line', data: {
      labels: data.trend.map((item) => item.date),
      datasets: [{ label: 'Daily live recall', data: data.trend.map((item) => item.recall), borderColor: '#a999ff', backgroundColor: 'rgba(169,153,255,.12)', fill: true, tension: .25 }]
    }, options });
  } catch (error) { showToast(error.message, true); }
}

function renderInsights() {
  const metrics = state.metrics;
  const selected = selectedModelMetrics();
  const importance = (selected.feature_importance || metrics.feature_importance).slice(0, 12).reverse();
  createChart('importance-chart', { type: 'bar', data: { labels: importance.map((item) => item.feature), datasets: [{
    label: 'Permutation importance', data: importance.map((item) => item.importance), backgroundColor: '#57d6a1', borderRadius: 5
  }] }, options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { ticks: { color: 'var(--muted)' }, grid: { color: 'var(--line)' } }, y: { ticks: { color: 'var(--muted)' }, grid: { display: false } } } } });
  const classes = metrics.class_distribution;
  const train = metrics.train_distribution;
  const after = selected.after_imbalance || metrics.after_imbalance;
  const usesSmote = displayModelName(selected).endsWith('_SMOTE');
  createChart('distribution-chart', { type: 'bar', data: { labels: ['Before: source data', usesSmote ? 'After: SMOTE' : 'After: class weighting'], datasets: [
    { label: 'Did not fail', data: [classes.not_failed, after.not_failed], backgroundColor: '#70a9ff', borderRadius: 5 },
    { label: 'Failed', data: [classes.failed, after.failed], backgroundColor: '#fb777f', borderRadius: 5 }
  ] }, options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: 'var(--muted)', font: { size: 10 } } } }, scales: { x: { stacked: true, ticks: { color: 'var(--muted)' }, grid: { display: false } }, y: { stacked: true, ticks: { color: 'var(--muted)' }, grid: { color: 'var(--line)' } } } } });
  const strategySummary = usesSmote
    ? `After SMOTE: ${after.not_failed.toLocaleString()} normal / ${after.failed.toLocaleString()} failures`
    : `Class weights applied; row counts unchanged: ${after.not_failed.toLocaleString()} normal / ${after.failed.toLocaleString()} failures`;
  $('#class-summary').innerHTML = `<span>Training split: ${train.not_failed.toLocaleString()} normal / ${train.failed.toLocaleString()} failures</span><span>${strategySummary}</span>`;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function renderUploadPreview(metadata) {
  const panel = $('#training-preview');
  if (!metadata) {
    panel.classList.add('hidden');
    return;
  }
  $('#training-preview-title').textContent = metadata.filename;
  $('#training-preview-meta').textContent =
    `${metadata.format} · ${Number(metadata.rows).toLocaleString()} rows · ` +
    `${metadata.columns.length} columns · ${formatBytes(metadata.size_bytes)} · ` +
    `Target: ${metadata.target_column} · Uploaded ${new Date(metadata.uploaded_at).toLocaleString()}`;
  const header = $('#training-preview-head');
  const body = $('#training-preview-body');
  panel.querySelector('.upload-preview-note')?.remove();
  header.replaceChildren();
  body.replaceChildren();
  const headingRow = document.createElement('tr');
  for (const column of metadata.columns) {
    const heading = document.createElement('th');
    heading.textContent = column;
    headingRow.appendChild(heading);
  }
  header.appendChild(headingRow);
  for (const row of metadata.preview) {
    const tableRow = document.createElement('tr');
    for (const column of metadata.columns) {
      const cell = document.createElement('td');
      const value = row[column];
      cell.textContent = value == null
        ? ''
        : typeof value === 'object' ? JSON.stringify(value) : String(value);
      tableRow.appendChild(cell);
    }
    body.appendChild(tableRow);
  }
  const note = document.createElement('p');
  note.className = 'upload-preview-note';
  note.textContent = `Preview shows ${metadata.preview.length} of ${Number(metadata.rows).toLocaleString()} uploaded rows.`;
  panel.appendChild(note);
  panel.classList.remove('hidden');
}

async function loadTrainingDataset() {
  try {
    const response = await api('/dataset');
    const metadata = await response.json();
    renderUploadPreview(metadata.uploaded === false ? null : metadata);
  } catch (error) {
    showToast(error.message, true);
  }
}

function updateUploadProgress(prefix, percentage, label) {
  const value = Math.max(0, Math.min(100, percentage));
  $(`#${prefix}-progress`).classList.remove('hidden');
  $(`#${prefix}-progress-label`).textContent = label;
  $(`#${prefix}-progress-percent`).textContent = `${value}%`;
  $(`#${prefix}-progress-bar`).style.width = `${value}%`;
}

function handleFileSelection(input, label, status, file) {
  const issue = validateUpload(file);
  if (issue) {
    input.value = '';
    label.textContent = 'Choose a CSV or Excel file';
    setMessage(status, issue, 'error');
    return false;
  }
  label.textContent = `${file.name} · ${formatBytes(file.size)}`;
  setMessage(status, 'Ready to upload.', 'success');
  return true;
}

function bindUploadControl(zone, input, label, status) {
  input.addEventListener('change', () => {
    const file = input.files[0];
    if (file) handleFileSelection(input, label, status, file);
  });
  zone.addEventListener('dragover', (event) => {
    event.preventDefault();
    zone.classList.add('dragover');
  });
  zone.addEventListener('dragleave', (event) => zone.classList.remove('dragover'));
  zone.addEventListener('drop', (event) => {
    event.preventDefault();
    zone.classList.remove('dragover');
    const file = event.dataTransfer.files[0];
    if (!file) return;
    const transfer = new DataTransfer();
    transfer.items.add(file);
    input.files = transfer.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

async function submitTraining(event) {
  event.preventDefault();
  const file = $('#training-file').files[0];
  if (!file) return setMessage($('#training-status'), 'Choose a CSV or XLSX file first.', 'error');
  const issue = validateUpload(file);
  if (issue) return setMessage($('#training-status'), issue, 'error');
  const data = new FormData();
  data.append('file', file);
  if ($('#target-column').value.trim()) data.append('target_column', $('#target-column').value.trim());
  const button = $('#train-button');
  setBusy(button, true, 'Training…');
  updateUploadProgress('training', 0, 'Uploading dataset…');
  setMessage($('#training-status'), '');
  try {
    const response = await uploadForm('/train', data, (progress) => {
      updateUploadProgress(
        'training',
        progress,
        progress === 100
          ? 'Upload complete · training and evaluating six models…'
          : `Uploading ${file.name}…`
      );
    });
    const result = response.data;
    state.metrics = result.metrics;
    state.activeModel = result.metrics.best_model.display_name || result.metrics.best_model.name;
    if (state.workspace && state.activeModel) {
      localStorage.setItem(`pg-active-model:${state.workspace.id}`, state.activeModel);
    }
    renderModelState();
    renderUploadPreview(result.upload);
    setMessage($('#training-status'), `${result.message} Selected ${displayModelName(result.metrics.best_model)}.`, 'success');
    showToast('Workspace model trained and saved.');
    await loadHistory();
  } catch (error) { setMessage($('#training-status'), error.message, 'error'); }
  finally { setBusy(button, false); $('#training-progress').classList.add('hidden'); }
}

async function recordFeedback(event) {
  const value = event.target.value;
  if (value === '' || !state.lastPredictionId) return;
  try {
    await api(`/history/${state.lastPredictionId}/feedback`, {
      method: 'POST', body: JSON.stringify({ actual_failure: value === 'true' })
    });
    $('#feedback-status').textContent = 'Actual outcome saved to this workspace.';
    await Promise.all([loadHistory(), loadLiveMetrics()]);
    showToast('Outcome recorded. Live performance updated.');
  } catch (error) { showToast(error.message, true); }
}

async function loadHistory({ silent = false } = {}) {
  if (!state.token) return false;
  try {
    const response = await api('/history?limit=100', { cache: 'no-store' });
    state.history = (await response.json()).items;
    renderHistory();
    return true;
  } catch (error) {
    if (!silent) showToast(error.message, true);
    return false;
  }
}

function renderHistory() {
  const body = $('#history-body');
  const hasHistory = state.history.length > 0;
  $('#history-empty').classList.toggle('hidden', hasHistory);
  $('#history-table-wrap').classList.toggle('hidden', !hasHistory);
  $('#export-history').disabled = !hasHistory;
  $('#clear-history').disabled = !hasHistory;
  body.innerHTML = state.history.map((item) => {
    const risk = item.failure_probability >= item.threshold ? 'High' : item.failure_probability >= item.threshold * .65 ? 'Medium' : 'Low';
    const actualText = item.actual_failure == null ? 'Awaiting outcome' : item.actual_failure ? 'Failed' : 'Did not fail';
    const outcomeControl = item.actual_failure == null
      ? `<select class="actual-select" data-feedback-id="${item.id}"><option value="">Record actual…</option><option value="true">Failed</option><option value="false">Did not fail</option></select>`
      : '<span class="muted">Recorded</span>';
    return `<tr><td>${new Date(item.created_at).toLocaleString()}</td><td>${item.predicted_failure ? 'Failure risk' : 'No failure'}</td><td>${escapeHtml(item.model_name || '—')}</td><td><span class="risk-badge ${risk.toLowerCase()}">${risk}</span></td><td>${percent(item.failure_probability)}</td><td>${actualText}</td><td>${outcomeControl}</td><td><button class="button button-danger history-delete" type="button" data-delete-id="${item.id}" aria-label="Delete prediction ${item.id}" title="Delete this prediction">Delete</button></td></tr>`;
  }).join('');
  body.querySelectorAll('[data-feedback-id]').forEach((select) => select.addEventListener('change', async () => {
    if (select.value === '') return;
    try {
      await api(`/history/${select.dataset.feedbackId}/feedback`, { method: 'POST', body: JSON.stringify({ actual_failure: select.value === 'true' }) });
      await Promise.all([loadHistory(), loadLiveMetrics()]);
      showToast('Actual outcome saved.');
    } catch (error) { showToast(error.message, true); }
  }));
  body.querySelectorAll('[data-delete-id]').forEach((button) => {
    button.addEventListener('click', () => deleteHistoryItem(button));
  });
}

async function deleteHistoryItem(button) {
  const predictionId = Number(button.dataset.deleteId);
  if (!Number.isSafeInteger(predictionId) || predictionId < 1) {
    showToast('This history entry has an invalid ID. Refresh the page and try again.', true);
    return;
  }
  if (!window.confirm(`Delete prediction ${predictionId}? This cannot be undone.`)) return;
  setBusy(button, true, 'Deleting…');
  try {
    const response = await api(`/history/${predictionId}`, { method: 'DELETE' });
    const result = await response.json();
    if (Number(result.prediction_id) !== predictionId) {
      throw new Error('The server did not confirm the requested prediction deletion.');
    }
    if (state.lastPredictionId === predictionId) {
      state.lastPredictionId = null;
      $('#prediction-feedback').classList.add('hidden');
    }
    state.history = state.history.filter((item) => item.id !== predictionId);
    renderHistory();
    const refreshed = await loadHistory({ silent: true });
    if (!refreshed) {
      showToast('Prediction was deleted, but the history refresh failed. Check your connection and refresh the page.', true);
      return;
    }
    if (state.history.some((item) => item.id === predictionId)) {
      throw new Error('The server confirmed deletion, but this prediction still appears in workspace history.');
    }
    await loadLiveMetrics();
    showToast(result.message || 'Prediction deleted.');
  } catch (error) {
    await loadHistory({ silent: true });
    showToast(error.message, true);
  } finally {
    if (button.isConnected) setBusy(button, false);
  }
}

async function clearHistory() {
  const button = $('#clear-history');
  if (!state.history.length) {
    showToast('This workspace history is already empty.');
    return;
  }
  if (!window.confirm('Delete all prediction history in this workspace? This cannot be undone.')) return;
  setBusy(button, true, 'Clearing…');
  try {
    const response = await api('/history', { method: 'DELETE' });
    const result = await response.json();
    const deletedCount = Number(result.deleted_count);
    if (!Number.isSafeInteger(deletedCount) || deletedCount < 0) {
      throw new Error('The server did not confirm how many history records were deleted.');
    }
    state.lastPredictionId = null;
    $('#prediction-feedback').classList.add('hidden');
    state.history = [];
    renderHistory();
    const refreshed = await loadHistory({ silent: true });
    if (!refreshed) {
      showToast('History was cleared, but the list refresh failed. Check your connection and refresh the page.', true);
      return;
    }
    if (state.history.length) {
      throw new Error(
        `The server confirmed deleting ${deletedCount} record(s), but ${state.history.length} record(s) are still listed. Retry after checking the server.`
      );
    }
    await loadLiveMetrics();
    showToast(`History cleared (${deletedCount} record${deletedCount === 1 ? '' : 's'} deleted).`);
  } catch (error) {
    await loadHistory({ silent: true });
    showToast(error.message, true);
  } finally {
    setBusy(button, false);
    button.disabled = state.history.length === 0;
  }
}

async function retrain() {
  const button = $('#retrain-button');
  setBusy(button, true, 'Retraining…');
  setMessage($('#retrain-message'), 'Training candidate with original data plus labeled feedback…');
  try {
    const response = await api('/retrain', { method: 'POST' });
    const result = await response.json();
    setMessage($('#retrain-message'), `${result.message} F1: ${percent(result.old_metrics.f1)} → ${percent(result.new_metrics.f1)}`, result.promoted ? 'success' : '');
    await loadMetrics();
    await loadLiveMetrics();
  } catch (error) { setMessage($('#retrain-message'), error.message, 'error'); }
  finally { setBusy(button, false); }
}

async function recommendThreshold() {
  const missed = Number($('#miss-cost').value);
  const falseAlarm = Number($('#false-cost').value);
  if (missed < 1 || falseAlarm < 1) return showToast('Both costs must be at least 1.', true);
  try {
    const response = await api(`/cost-threshold?missed_failure_cost=${missed}&false_alarm_cost=${falseAlarm}&model_name=${encodeURIComponent(state.activeModel || '')}`);
    const result = await response.json();
    $('#cost-result').textContent = `${result.model_name}: threshold ${result.threshold.toFixed(3)} · estimated cost ${result.estimated_cost.toFixed(2)}`;
  } catch (error) { showToast(error.message, true); }
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let value = '';
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (quoted) {
      if (character === '"' && text[index + 1] === '"') {
        value += '"';
        index += 1;
      } else if (character === '"') {
        quoted = false;
      } else {
        value += character;
      }
    } else if (character === '"') {
      quoted = true;
    } else if (character === ',') {
      row.push(value);
      value = '';
    } else if (character === '\n' || character === '\r') {
      if (character === '\r' && text[index + 1] === '\n') index += 1;
      row.push(value);
      if (row.some((cell) => cell !== '')) rows.push(row);
      row = [];
      value = '';
    } else {
      value += character;
    }
  }
  if (value !== '' || row.length) {
    row.push(value);
    if (row.some((cell) => cell !== '')) rows.push(row);
  }
  return rows;
}

function renderBatchResults(csv, filename, totalRows, modelName) {
  const rows = parseCsv(csv);
  if (rows.length < 2) throw new Error('The server returned no batch prediction rows.');
  const columns = rows[0];
  const resultRows = rows.slice(1);
  const previewLimit = 100;
  $('#batch-head').replaceChildren();
  $('#batch-body').replaceChildren();
  const heading = document.createElement('tr');
  for (const column of columns) {
    const cell = document.createElement('th');
    cell.textContent = column;
    heading.appendChild(cell);
  }
  $('#batch-head').appendChild(heading);
  for (const row of resultRows.slice(0, previewLimit)) {
    const tableRow = document.createElement('tr');
    columns.forEach((_, columnIndex) => {
      const cell = document.createElement('td');
      cell.textContent = row[columnIndex] || '';
      tableRow.appendChild(cell);
    });
    $('#batch-body').appendChild(tableRow);
  }
  $('#batch-result-meta').textContent =
    `${filename} · ${Number(totalRows).toLocaleString()} predictions · ${modelName}`;
  $('#batch-result-note').textContent = totalRows > previewLimit
    ? `Showing the first ${previewLimit} rows; the downloaded CSV contains every result.`
    : `Showing all ${resultRows.length} prediction results.`;
  $('#batch-result').classList.remove('hidden');
}

async function batchPredict() {
  const file = $('#batch-file').files[0];
  if (!file) return setMessage($('#batch-status'), 'Choose a CSV or XLSX file first.', 'error');
  const issue = validateUpload(file);
  if (issue) return setMessage($('#batch-status'), issue, 'error');
  const form = new FormData();
  form.append('file', file);
  if (state.activeModel) form.append('model_name', state.activeModel);
  const button = $('#batch-button');
  setBusy(button, true, 'Predicting…');
  $('#batch-result').classList.add('hidden');
  updateUploadProgress('batch', 0, 'Uploading sensor rows…');
  try {
    const response = await uploadForm('/predict/batch', form, (progress) => {
      updateUploadProgress(
        'batch',
        progress,
        progress === 100 ? 'Upload complete · predicting uploaded rows…' : `Uploading ${file.name}…`
      );
    }, 'blob');
    const blob = response.data;
    const csv = await blob.text();
    const count = response.getHeader('X-PredictiveGuard-Row-Count') || 0;
    renderBatchResults(csv, file.name, count, state.activeModel || 'workspace model');
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'predictiveguard-results.csv';
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    setMessage($('#batch-status'), `Batch predictions complete for ${Number(count).toLocaleString()} rows. Full results downloaded as CSV.`, 'success');
    showToast('Batch results downloaded.');
    await Promise.all([loadHistory(), loadLiveMetrics()]);
  } catch (error) { setMessage($('#batch-status'), error.message, 'error'); }
  finally {
    setBusy(button, false);
    $('#batch-progress').classList.add('hidden');
  }
}

function exportHistory() {
  if (!state.history.length) return showToast('There is no prediction history to export.', true);
  const columns = ['created_at', 'failure_probability', 'predicted_failure', 'actual_failure', 'threshold', 'model_name', 'values'];
  const quote = (value) => `"${String(value ?? '').replaceAll('"', '""')}"`;
  const csv = [columns.join(','), ...state.history.map((item) => columns.map((col) => quote(col === 'values' ? JSON.stringify(item[col]) : item[col])).join(','))].join('\n');
  downloadText(csv, 'predictiveguard-history.csv', 'text/csv');
}

function addChatMessage(text, kind, source = '') {
  const messages = $('#assistant-messages');
  const bubble = document.createElement('div');
  bubble.className = `chat-message ${kind}-message`;
  bubble.textContent = text;
  messages.appendChild(bubble);
  if (source) {
    const attribution = document.createElement('div');
    attribution.className = 'chat-source';
    attribution.textContent = `Based on ${source}`;
    messages.appendChild(attribution);
  }
  messages.scrollTop = messages.scrollHeight;
}

async function askAssistant(question) {
  const cleaned = question.trim();
  if (!cleaned) return;
  addChatMessage(cleaned, 'user');
  const input = $('#assistant-input');
  const submit = $('#assistant-form button');
  input.value = '';
  input.disabled = true;
  submit.disabled = true;
  const pending = document.createElement('div');
  pending.className = 'chat-message assistant-message';
  pending.textContent = 'Checking this workspace’s model…';
  $('#assistant-messages').appendChild(pending);
  try {
    const response = await api('/assistant', {
      method: 'POST',
      body: JSON.stringify({
        message: cleaned,
        prediction_id: state.lastPredictionId,
        model_name: state.activeModel
      })
    });
    const answer = await response.json();
    pending.remove();
    addChatMessage(answer.answer, 'assistant', answer.source);
    if (answer.suggestions?.length) {
      const suggestions = document.createElement('div');
      suggestions.className = 'suggestion-list';
      for (const prompt of answer.suggestions) {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'chat-suggestion';
        chip.textContent = prompt;
        chip.addEventListener('click', () => askAssistant(prompt));
        suggestions.appendChild(chip);
      }
      $('#assistant-messages').appendChild(suggestions);
    }
  } catch (error) {
    pending.textContent = error.message;
    pending.classList.add('error');
  } finally {
    input.disabled = false;
    submit.disabled = false;
    input.focus();
    $('#assistant-messages').scrollTop = $('#assistant-messages').scrollHeight;
  }
}

function downloadText(content, filename, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement('a');
  link.href = url; link.download = filename; link.click();
  URL.revokeObjectURL(url);
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);
}

function changeTab(tab) {
  $$('.nav-tab').forEach((button) => button.classList.toggle('active', button.dataset.tab === tab));
  $$('.tab-panel').forEach((panel) => panel.classList.toggle('active', panel.id === `tab-${tab}`));
  if (tab === 'performance' && state.metrics) {
    requestAnimationFrame(renderPerformance);
  }
  if (tab === 'insights' && state.metrics) {
    requestAnimationFrame(renderInsights);
  }
}

function init() {
  $('#auth-form').addEventListener('submit', authenticate);
  $$('.auth-tab').forEach((button) => button.addEventListener('click', () => {
    state.authMode = button.dataset.authMode;
    $$('.auth-tab').forEach((tab) => tab.classList.toggle('active', tab === button));
    $('#auth-submit').innerHTML = state.authMode === 'login' ? 'Sign in securely <span>→</span>' : 'Create private workspace <span>→</span>';
    $('#workspace-password').autocomplete = state.authMode === 'login' ? 'current-password' : 'new-password';
  }));
  $('#signout-button').addEventListener('click', signOut);
  $('#theme-toggle').addEventListener('click', () => {
    document.documentElement.dataset.theme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    localStorage.setItem('pg-theme', document.documentElement.dataset.theme);
    if (state.metrics) renderModelState();
  });
  $$('.nav-tab').forEach((button) => button.addEventListener('click', () => changeTab(button.dataset.tab)));
  $$('.go-train').forEach((button) => button.addEventListener('click', () => changeTab('insights')));
  $('#prediction-form').addEventListener('submit', submitPrediction);
  $('#sample-button').addEventListener('click', () => {
    resetSensorInputs();
    showToast('Loaded the training-data median sample.');
  });
  $('#clear-button').addEventListener('click', () => {
    resetSensorInputs();
    showToast('Inputs reset to this workspace’s sample values.');
  });
  $('#training-form').addEventListener('submit', submitTraining);
  bindUploadControl(
    $('#training-drop-zone'), $('#training-file'), $('#training-file-label'), $('#training-status')
  );
  bindUploadControl(
    $('#batch-drop-zone'), $('#batch-file'), $('#batch-file-label'), $('#batch-status')
  );
  $('#batch-button').addEventListener('click', batchPredict);
  $('#actual-outcome').addEventListener('change', recordFeedback);
  $('#retrain-button').addEventListener('click', retrain);
  $('#cost-button').addEventListener('click', recommendThreshold);
  $('#export-history').addEventListener('click', exportHistory);
  $('#clear-history').addEventListener('click', clearHistory);
  $('#assistant-toggle').addEventListener('click', () => {
    $('#assistant-panel').classList.toggle('hidden');
    if (!$('#assistant-panel').classList.contains('hidden')) $('#assistant-input').focus();
  });
  $('#assistant-nav-open').addEventListener('click', () => {
    $('#assistant-panel').classList.remove('hidden');
    $('#assistant-input').focus();
  });
  $('#assistant-close').addEventListener('click', () => $('#assistant-panel').classList.add('hidden'));
  $('#assistant-form').addEventListener('submit', (event) => {
    event.preventDefault();
    askAssistant($('#assistant-input').value);
  });
  $$('.chat-suggestion').forEach((button) => button.addEventListener('click', () => askAssistant(button.textContent)));
  document.documentElement.dataset.theme = localStorage.getItem('pg-theme') || 'dark';
  if (state.token) loadWorkspace();
}

document.addEventListener('DOMContentLoaded', init);
