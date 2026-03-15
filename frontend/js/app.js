/* ═══════════════════════════════════════════════════════════════
   AutoML Studio — app.js
   Single-file frontend application (vanilla JS, no frameworks)
   ═══════════════════════════════════════════════════════════════ */

'use strict';

// ─── Configuration ────────────────────────────────────────────
const API_BASE = '/api';          // resolved against the host serving the page
const POLL_INTERVAL_MS = 2000;    // status polling cadence

// ─── Application State ────────────────────────────────────────
const state = {
  currentStep: 1,
  datasetId: null,
  datasetInfo: null,
  jobId: null,
  results: null,
  pollingTimer: null,
  activeCharts: {},   // name → Chart instance (for cleanup / re-render)
};

// ─────────────────────────────────────────────────────────────
//  API helpers
// ─────────────────────────────────────────────────────────────

async function apiFetch(path, options = {}) {
  let resp;
  try {
    resp = await fetch(`${API_BASE}${path}`, options);
  } catch (_netErr) {
    throw new Error('Cannot reach the server. Make sure the backend is running on port 8000.');
  }

  let data = null;
  const ct = resp.headers.get('content-type') || '';
  if (ct.includes('application/json')) {
    try { data = await resp.json(); } catch (_) { /* empty body */ }
  }

  if (!resp.ok) {
    const msg = data?.detail || data?.message || `HTTP ${resp.status}`;
    throw new Error(msg);
  }
  return data;
}

async function uploadFile(file) {
  const form = new FormData();
  form.append('file', file);

  let resp;
  try {
    resp = await fetch(`${API_BASE}/upload`, { method: 'POST', body: form });
  } catch (_netErr) {
    throw new Error('Cannot reach the server. Make sure the backend is running:\n  cd backend && python main.py');
  }

  let data = null;
  const ct = resp.headers.get('content-type') || '';
  if (ct.includes('application/json')) {
    try { data = await resp.json(); } catch (_) { /* ignore parse error */ }
  }

  if (!resp.ok) {
    throw new Error(data?.detail || `Server error (HTTP ${resp.status})`);
  }
  if (!data) {
    throw new Error(
      `Server returned an empty response (HTTP ${resp.status}). ` +
      'If you opened this file directly in the browser, open http://localhost:8000 instead.'
    );
  }
  return data;
}

async function startTraining(payload) {
  return apiFetch('/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

async function pollStatus(jobId) {
  return apiFetch(`/status/${jobId}`);
}

async function fetchResults(jobId) {
  return apiFetch(`/results/${jobId}`);
}

// ─────────────────────────────────────────────────────────────
//  Step navigation
// ─────────────────────────────────────────────────────────────

function goToStep(n) {
  // Hide all panels
  document.querySelectorAll('.step-panel').forEach(p => p.classList.remove('active'));
  // Show target panel
  document.getElementById(`panel-step-${n}`)?.classList.add('active');

  // Update nav items
  document.querySelectorAll('.step-item').forEach(el => {
    const step = parseInt(el.dataset.step, 10);
    el.classList.remove('active', 'done');
    if (step === n) el.classList.add('active');
    else if (step < n) el.classList.add('done');
  });

  state.currentStep = n;
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ─────────────────────────────────────────────────────────────
//  Toast notifications
// ─────────────────────────────────────────────────────────────

let toastTimer = null;
function showToast(msg, type = 'info') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = `toast ${type}`;
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), 4000);
}

// ─────────────────────────────────────────────────────────────
//  Step 1 — Upload
// ─────────────────────────────────────────────────────────────

function initUploadArea() {
  const dropZone   = document.getElementById('drop-zone');
  const fileInput  = document.getElementById('file-input');
  const browseBtn  = document.getElementById('browse-btn');
  const clearBtn   = document.getElementById('clear-file-btn');
  const nextBtn    = document.getElementById('next-to-configure-btn');

  // Browse button opens hidden file input
  browseBtn.addEventListener('click', () => fileInput.click());
  dropZone.addEventListener('click', e => {
    if (e.target !== browseBtn) fileInput.click();
  });
  dropZone.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') fileInput.click();
  });

  // File selected via picker
  fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
  });

  // Drag & drop
  dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  // Clear / re-upload
  clearBtn.addEventListener('click', resetUpload);

  // Proceed to configure step
  nextBtn.addEventListener('click', () => {
    populateConfigFromDataset(state.datasetInfo);
    goToStep(2);
  });
}

function resetUpload() {
  state.datasetId = null;
  state.datasetInfo = null;
  document.getElementById('file-input').value = '';
  document.getElementById('file-info-card').classList.add('hidden');
  document.getElementById('drop-zone').classList.remove('hidden');
  hideError('upload-error');
}

async function handleFile(file) {
  hideError('upload-error');

  if (!file.name.toLowerCase().endsWith('.csv')) {
    showError('upload-error', 'Only CSV files are supported.');
    return;
  }
  if (file.size > 100 * 1024 * 1024) {
    showError('upload-error', 'File is larger than 100 MB.');
    return;
  }

  // Show uploading progress
  const progressWrap = document.getElementById('upload-progress-wrap');
  const progressBar  = document.getElementById('upload-progress-bar');
  const progressLbl  = document.getElementById('upload-progress-label');
  document.getElementById('drop-zone').classList.add('hidden');
  progressWrap.classList.remove('hidden');
  progressBar.style.width = '30%';
  progressLbl.textContent = 'Uploading…';

  try {
    const data = await uploadFile(file);
    progressBar.style.width = '100%';
    progressLbl.textContent = 'Processing…';

    setTimeout(() => {
      progressWrap.classList.add('hidden');
      renderFileInfo(data);
      state.datasetId = data.dataset_id;
      state.datasetInfo = data;
    }, 400);
  } catch (err) {
    progressWrap.classList.add('hidden');
    document.getElementById('drop-zone').classList.remove('hidden');
    showError('upload-error', `Upload failed: ${err.message}`);
  }
}

function renderFileInfo(data) {
  document.getElementById('info-filename').textContent = data.filename;
  document.getElementById('info-meta').textContent =
    `${data.n_rows.toLocaleString()} rows · ${data.n_cols} columns`;

  // Column table
  const tbody = document.getElementById('columns-tbody');
  tbody.innerHTML = '';
  (data.columns || []).forEach(col => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${escHtml(col.name)}</strong></td>
      <td><span class="badge-type ${col.type}">${col.type}</span></td>
      <td>${col.n_unique.toLocaleString()}</td>
      <td style="color:${col.missing_pct > 20 ? 'var(--clr-warning)' : 'inherit'}">
        ${col.missing_pct}%
      </td>`;
    tbody.appendChild(tr);
  });

  // Preview table
  if (data.preview?.length) {
    const cols = Object.keys(data.preview[0]);
    let html = '<table class="data-table"><thead><tr>';
    cols.forEach(c => { html += `<th>${escHtml(c)}</th>`; });
    html += '</tr></thead><tbody>';
    data.preview.forEach(row => {
      html += '<tr>';
      cols.forEach(c => { html += `<td>${escHtml(String(row[c]))}</td>`; });
      html += '</tr>';
    });
    html += '</tbody></table>';
    document.getElementById('preview-table-wrap').innerHTML = html;
  }

  document.getElementById('file-info-card').classList.remove('hidden');
}

// ─────────────────────────────────────────────────────────────
//  Step 2 — Configure
// ─────────────────────────────────────────────────────────────

function initConfigStep() {
  // Slider live-update badges
  const sliders = [
    { slider: 'cv-folds-input', badge: 'cv-folds-badge', fmt: v => v },
    { slider: 'test-size-input', badge: 'test-size-badge', fmt: v => `${v}%` },
    { slider: 'n-iter-input', badge: 'n-iter-badge', fmt: v => v },
  ];
  sliders.forEach(({ slider, badge, fmt }) => {
    const el = document.getElementById(slider);
    const bdg = document.getElementById(badge);
    el.addEventListener('input', () => { bdg.textContent = fmt(el.value); });
  });

  // Radio card click behaviour
  document.querySelectorAll('.radio-card').forEach(card => {
    card.addEventListener('click', () => {
      document.querySelectorAll('.radio-card').forEach(c => c.classList.remove('selected'));
      card.classList.add('selected');
    });
  });

  document.getElementById('back-to-upload-btn').addEventListener('click', () => goToStep(1));

  document.getElementById('start-training-btn').addEventListener('click', handleStartTraining);
}

function populateConfigFromDataset(info) {
  if (!info) return;
  const sel = document.getElementById('target-column-select');
  sel.innerHTML = '';
  (info.columns || []).forEach(col => {
    const opt = document.createElement('option');
    opt.value = col.name;
    opt.textContent = `${col.name}  (${col.type})`;
    sel.appendChild(opt);
  });

  // Auto-select last column as a common convention
  if (info.columns?.length) {
    sel.value = info.columns[info.columns.length - 1].name;
    updateTargetHint(info.columns[info.columns.length - 1]);
  }

  sel.addEventListener('change', () => {
    const col = info.columns.find(c => c.name === sel.value);
    if (col) updateTargetHint(col);
  });
}

function updateTargetHint(col) {
  const hint = document.getElementById('target-hint');
  hint.textContent = `${col.n_unique} unique values · ${col.missing_pct}% missing`;
  // Auto-suggest task type
  if (col.type === 'numeric' && col.n_unique > 20) {
    setTaskType('regression');
  } else {
    setTaskType('classification');
  }
}

function setTaskType(type) {
  document.querySelectorAll('.radio-card').forEach(card => {
    const input = card.querySelector('input[type="radio"]');
    card.classList.toggle('selected', input.value === type);
    input.checked = (input.value === type);
  });
}

async function handleStartTraining() {
  hideError('config-error');
  const targetCol  = document.getElementById('target-column-select').value;
  const taskType   = document.querySelector('input[name="task_type"]:checked')?.value;
  const cvFolds    = parseInt(document.getElementById('cv-folds-input').value, 10);
  const testSize   = parseInt(document.getElementById('test-size-input').value, 10) / 100;
  const nIter      = parseInt(document.getElementById('n-iter-input').value, 10);

  if (!targetCol) { showError('config-error', 'Please select a target column.'); return; }
  if (!taskType)  { showError('config-error', 'Please select a task type.'); return; }

  goToStep(3);
  resetTrainingUI();

  try {
    const { job_id } = await startTraining({
      dataset_id: state.datasetId,
      target_column: targetCol,
      task_type: taskType,
      cv_folds: cvFolds,
      test_size: testSize,
      n_iter: nIter,
    });
    state.jobId = job_id;
    startPolling(job_id);
  } catch (err) {
    goToStep(2);
    showError('config-error', `Failed to start training: ${err.message}`);
  }
}

// ─────────────────────────────────────────────────────────────
//  Step 3 — Training (polling)
// ─────────────────────────────────────────────────────────────

function resetTrainingUI() {
  setProgress(0, 'Initialising…');
  document.getElementById('training-log').innerHTML = '';
  document.getElementById('spinner-wrap').innerHTML = '<div class="spinner" aria-hidden="true"></div>';
  hideError('training-error');
}

function setProgress(pct, message) {
  const fill   = document.getElementById('training-progress-fill');
  const pctLbl = document.getElementById('training-progress-pct');
  const status = document.getElementById('training-status-text');
  if (fill) fill.style.width = `${pct}%`;
  if (pctLbl) pctLbl.textContent = `${pct}%`;
  if (status) status.textContent = message;

  if (message) appendLog(message);
}

function appendLog(msg) {
  const log = document.getElementById('training-log');
  if (!log) return;
  const line = document.createElement('div');
  const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  line.textContent = `[${now}]  ${msg}`;
  log.appendChild(line);
  log.scrollTop = log.scrollHeight;
}

function startPolling(jobId) {
  if (state.pollingTimer) clearInterval(state.pollingTimer);
  state.pollingTimer = setInterval(() => pollJob(jobId), POLL_INTERVAL_MS);
}

function stopPolling() {
  if (state.pollingTimer) {
    clearInterval(state.pollingTimer);
    state.pollingTimer = null;
  }
}

async function pollJob(jobId) {
  try {
    const status = await pollStatus(jobId);
    setProgress(status.progress || 0, status.message || '');

    if (status.status === 'completed') {
      stopPolling();
      onTrainingComplete(jobId);
    } else if (status.status === 'failed') {
      stopPolling();
      onTrainingFailed(status.error || 'Unknown error');
    }
  } catch (_err) {
    // transient network glitch — keep polling
  }
}

async function onTrainingComplete(jobId) {
  setProgress(100, 'Fetching results…');

  // Replace spinner with check-mark
  document.getElementById('spinner-wrap').innerHTML =
    '<div class="spinner done" style="font-size:1.5rem;display:grid;place-items:center;color:var(--clr-success)">✓</div>';

  try {
    const results = await fetchResults(jobId);
    state.results = results;
    renderResults(results);
    populatePredictIdColumns(state.datasetInfo);
    goToStep(4);
    showToast('Training complete! 🎉', 'success');
  } catch (err) {
    showError('training-error', `Could not fetch results: ${err.message}`);
  }
}

function onTrainingFailed(errorMsg) {
  document.getElementById('spinner-wrap').innerHTML =
    '<div style="font-size:2rem;color:var(--clr-danger)">✕</div>';
  document.getElementById('training-status-text').textContent = 'Training failed';
  showError('training-error', errorMsg);
}

// ─────────────────────────────────────────────────────────────
//  Step 4 — Results
// ─────────────────────────────────────────────────────────────

function renderResults(r) {
  // Header summary
  document.getElementById('result-best-model').textContent = r.best_model || '—';
  document.getElementById('result-task').textContent = r.task_type || '—';
  document.getElementById('result-training-time').textContent =
    r.training_time != null ? `${r.training_time}s` : '—';

  // Metric cards
  renderMetricCards(r);

  // Dataset info strip
  renderDatasetStrip(r.dataset_info);

  // Destroy old charts
  Object.values(state.activeCharts).forEach(c => c?.destroy?.());
  state.activeCharts = {};

  // Model comparison (always)
  if (r.model_comparison?.length) renderModelComparison(r.model_comparison);

  // Feature importance
  if (r.feature_importance?.length) {
    document.getElementById('card-feature-importance').classList.remove('hidden');
    renderFeatureImportance(r.feature_importance);
  }

  if (r.task_type === 'classification') {
    if (r.confusion_matrix?.length) {
      document.getElementById('card-confusion-matrix').classList.remove('hidden');
      renderConfusionMatrix(r.confusion_matrix);
    }
    if (r.roc_curve) {
      document.getElementById('card-roc-curve').classList.remove('hidden');
      renderRocCurve(r.roc_curve);
    }
  } else {
    if (r.predictions) {
      document.getElementById('card-predictions').classList.remove('hidden');
      renderPredictionsScatter(r.predictions);
    }
  }

  // Best params
  if (r.best_params) {
    document.getElementById('best-params-pre').textContent =
      JSON.stringify(r.best_params, null, 2);
    document.getElementById('best-params-details').classList.remove('hidden');
  }
}

function renderMetricCards(r) {
  const row = document.getElementById('metrics-row');
  row.innerHTML = '';

  const metrics = r.task_type === 'classification'
    ? [
        { key: 'accuracy',  label: 'Accuracy',  pct: true },
        { key: 'precision', label: 'Precision', pct: true },
        { key: 'recall',    label: 'Recall',    pct: true },
        { key: 'f1',        label: 'F1 Score',  pct: true },
        { key: 'roc_auc',   label: 'ROC-AUC',   pct: true },
      ]
    : [
        { key: 'r2',   label: 'R²',   pct: true },
        { key: 'mae',  label: 'MAE',  pct: false },
        { key: 'rmse', label: 'RMSE', pct: false },
        { key: 'mape', label: 'MAPE', pct: false, suffix: '%' },
      ];

  metrics.forEach(({ key, label, pct, suffix }) => {
    const val = r.metrics?.[key];
    if (val == null) return;

    const displayed = pct ? `${(val * 100).toFixed(1)}%` : (suffix ? `${val}${suffix}` : String(val));

    // Colour coding for classification metrics / R²
    let cls = '';
    if (pct && key !== 'mape') {
      cls = val >= 0.85 ? 'good' : val >= 0.6 ? 'ok' : 'bad';
    }

    const card = document.createElement('div');
    card.className = 'metric-card';
    card.innerHTML = `
      <p class="metric-label">${escHtml(label)}</p>
      <p class="metric-value ${cls}">${escHtml(displayed)}</p>`;
    row.appendChild(card);
  });
}

function renderDatasetStrip(info) {
  if (!info) return;
  const strip = document.getElementById('dataset-strip');
  strip.innerHTML = '';
  const pills = [
    ['Total rows', info.total_rows?.toLocaleString()],
    ['Train rows', info.train_rows?.toLocaleString()],
    ['Test rows', info.test_rows?.toLocaleString()],
    ['Original features', info.original_features],
    ['Selected features', info.selected_features],
  ];
  pills.forEach(([label, value]) => {
    if (value == null) return;
    const p = document.createElement('span');
    p.className = 'ds-pill';
    p.innerHTML = `${escHtml(label)}: <strong>${escHtml(String(value))}</strong>`;
    strip.appendChild(p);
  });
}

// ─────────────────────────────────────────────────────────────
//  Chart renderers
// ─────────────────────────────────────────────────────────────

const CHART_DEFAULTS = {
  plugins: { legend: { labels: { color: '#8890b0', font: { size: 11 } } } },
  scales: {
    x: { ticks: { color: '#8890b0' }, grid: { color: 'rgba(255,255,255,.05)' } },
    y: { ticks: { color: '#8890b0' }, grid: { color: 'rgba(255,255,255,.05)' } },
  },
};

function renderModelComparison(comparison) {
  const labels = comparison.map(c => c.model);
  const cvScores = comparison.map(c => +(c.cv_mean * 100).toFixed(2));
  const tunedScores = comparison.map(c => c.tuned_score != null ? +(c.tuned_score * 100).toFixed(2) : null);

  const ctx = document.getElementById('chart-model-comparison');
  state.activeCharts.modelComparison = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        {
          label: 'CV Score (%)',
          data: cvScores,
          backgroundColor: 'rgba(108,99,255,.7)',
          borderColor: '#6c63ff',
          borderWidth: 1,
          borderRadius: 4,
        },
        {
          label: 'Tuned Score (%)',
          data: tunedScores,
          backgroundColor: 'rgba(0,212,170,.7)',
          borderColor: '#00d4aa',
          borderWidth: 1,
          borderRadius: 4,
        },
      ],
    },
    options: {
      ...CHART_DEFAULTS,
      responsive: true,
      plugins: {
        ...CHART_DEFAULTS.plugins,
        tooltip: {
          callbacks: {
            label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y}%`,
          },
        },
      },
      scales: {
        ...CHART_DEFAULTS.scales,
        y: { ...CHART_DEFAULTS.scales.y, beginAtZero: false, min: 0, max: 100 },
      },
    },
  });
}

function renderFeatureImportance(features) {
  const top = features.slice(0, 15);
  const labels = top.map(f => f.feature);
  const values = top.map(f => +(f.importance * 100).toFixed(3));

  const ctx = document.getElementById('chart-feature-importance');
  state.activeCharts.featureImportance = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Importance (%)',
        data: values,
        backgroundColor: top.map((_, i) => `hsl(${240 + i * 12}, 70%, 60%)`),
        borderRadius: 4,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      plugins: { ...CHART_DEFAULTS.plugins, legend: { display: false } },
      scales: {
        x: { ...CHART_DEFAULTS.scales.x, beginAtZero: true },
        y: { ...CHART_DEFAULTS.scales.y, ticks: { color: '#e2e4f0', font: { size: 11 } } },
      },
    },
  });
}

function renderConfusionMatrix(matrix) {
  const container = document.getElementById('confusion-matrix-container');
  const n = matrix.length;

  // Compute colour scale
  const max = Math.max(...matrix.flat());
  const pct = val => Math.round((val / max) * 80);

  let html = '<div class="cm-table-wrap"><table class="cm-table"><thead><tr><th></th>';
  for (let j = 0; j < n; j++) html += `<th>Pred ${j}</th>`;
  html += '</tr></thead><tbody>';

  matrix.forEach((row, i) => {
    html += `<tr><th style="text-align:right;padding-right:10px;color:var(--clr-muted)">Actual ${i}</th>`;
    row.forEach((val, j) => {
      const isCorrect = i === j;
      const bg = isCorrect
        ? `rgba(76,222,158,${pct(val) / 100})`
        : `rgba(255,92,92,${pct(val) / 100 * 0.6})`;
      html += `<td style="background:${bg}">${val.toLocaleString()}</td>`;
    });
    html += '</tr>';
  });

  html += '</tbody></table></div>';
  container.innerHTML = html;
}

function renderRocCurve(roc) {
  const ctx = document.getElementById('chart-roc-curve');
  const n = roc.fpr.length;
  const data = roc.fpr.map((x, i) => ({ x: parseFloat(x.toFixed(4)), y: parseFloat(roc.tpr[i].toFixed(4)) }));

  state.activeCharts.rocCurve = new Chart(ctx, {
    type: 'line',
    data: {
      datasets: [
        {
          label: `AUC = ${roc.auc.toFixed(3)}`,
          data,
          borderColor: '#6c63ff',
          borderWidth: 2,
          fill: true,
          backgroundColor: 'rgba(108,99,255,.1)',
          pointRadius: 0,
          tension: 0.1,
        },
        {
          label: 'Random (diagonal)',
          data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
          borderColor: 'rgba(255,255,255,.3)',
          borderWidth: 1,
          borderDash: [4, 4],
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: { ...CHART_DEFAULTS.plugins },
      scales: {
        x: { ...CHART_DEFAULTS.scales.x, type: 'linear', min: 0, max: 1, title: { display: true, text: 'FPR', color: '#8890b0' } },
        y: { ...CHART_DEFAULTS.scales.y, min: 0, max: 1, title: { display: true, text: 'TPR', color: '#8890b0' } },
      },
    },
  });
}

function renderPredictionsScatter(predictions) {
  const actual    = predictions.actual;
  const predicted = predictions.predicted;
  const data = actual.map((a, i) => ({ x: a, y: predicted[i] }));

  // Diagonal line (perfect fit)
  const minV = Math.min(...actual);
  const maxV = Math.max(...actual);

  const ctx = document.getElementById('chart-predictions');
  state.activeCharts.predictions = new Chart(ctx, {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Predictions',
          data,
          backgroundColor: 'rgba(108,99,255,.6)',
          pointRadius: 3,
        },
        {
          label: 'Perfect fit',
          data: [{ x: minV, y: minV }, { x: maxV, y: maxV }],
          type: 'line',
          borderColor: 'rgba(255,255,255,.3)',
          borderWidth: 1,
          borderDash: [4, 4],
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: { ...CHART_DEFAULTS.plugins },
      scales: {
        x: { ...CHART_DEFAULTS.scales.x, title: { display: true, text: 'Actual', color: '#8890b0' } },
        y: { ...CHART_DEFAULTS.scales.y, title: { display: true, text: 'Predicted', color: '#8890b0' } },
      },
    },
  });
}

// ─────────────────────────────────────────────────────────────
//  Step 4 — Predict on test data
// ─────────────────────────────────────────────────────────────

function initPredictSection() {
  const dropZone   = document.getElementById('predict-drop-zone');
  const fileInput  = document.getElementById('predict-file-input');
  const browseBtn  = document.getElementById('predict-browse-btn');
  const resetBtn   = document.getElementById('predict-reset-btn');

  browseBtn.addEventListener('click', () => fileInput.click());
  dropZone.addEventListener('click', e => { if (e.target !== browseBtn) fileInput.click(); });
  dropZone.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') fileInput.click(); });

  fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) handlePredictFile(fileInput.files[0]);
  });

  dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const f = e.dataTransfer.files[0];
    if (f) handlePredictFile(f);
  });

  resetBtn.addEventListener('click', resetPredictSection);

  document.getElementById('download-submission-btn').addEventListener('click', () => {
    if (state.jobId) downloadFile(`/download/${state.jobId}/submission`);
  });
}

function populatePredictIdColumns(datasetInfo) {
  // Called when dataset info is available (after training completes)
  const sel = document.getElementById('id-col-select');
  sel.innerHTML = '<option value="">— use row index —</option>';
  (datasetInfo?.columns || []).forEach(col => {
    const opt = document.createElement('option');
    opt.value = col.name;
    opt.textContent = `${col.name}  (${col.type})`;
    sel.appendChild(opt);
  });
}

async function handlePredictFile(file) {
  hideError('predict-error');

  if (!file.name.toLowerCase().endsWith('.csv')) {
    showError('predict-error', 'Only CSV files are supported.');
    return;
  }

  // Show progress
  const progressWrap = document.getElementById('predict-progress-wrap');
  const progressBar  = document.getElementById('predict-progress-bar');
  const progressLbl  = document.getElementById('predict-progress-label');
  document.getElementById('predict-drop-zone').classList.add('hidden');
  progressWrap.classList.remove('hidden');
  progressBar.style.width = '30%';
  progressLbl.textContent = 'Uploading and running predictions…';

  const idCol = document.getElementById('id-col-select').value;
  const form  = new FormData();
  form.append('file', file);
  form.append('id_columns', idCol);

  try {
    const resp = await fetch(`${API_BASE}/predict/${state.jobId}`, {
      method: 'POST',
      body: form,
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data?.detail || `Server error (HTTP ${resp.status})`);

    progressBar.style.width = '100%';
    progressLbl.textContent = 'Done!';

    setTimeout(() => {
      progressWrap.classList.add('hidden');
      renderPredictResult(data);
    }, 300);
  } catch (err) {
    progressWrap.classList.add('hidden');
    document.getElementById('predict-drop-zone').classList.remove('hidden');
    showError('predict-error', `Prediction failed: ${err.message}`);
  }
}

function renderPredictResult(data) {
  const card = document.getElementById('predict-result-card');
  document.getElementById('predict-result-title').textContent =
    `${data.n_rows.toLocaleString()} predictions generated`;

  const uniqueList = (data.unique_predictions || []).join(', ');
  document.getElementById('predict-result-meta').textContent =
    `Columns: ${data.columns.join(' · ')}${uniqueList ? ' · Unique values: ' + uniqueList : ''}`;

  // Preview table
  if (data.preview?.length) {
    const cols = Object.keys(data.preview[0]);
    let html = '<table class="data-table"><thead><tr>';
    cols.forEach(c => { html += `<th>${escHtml(c)}</th>`; });
    html += '</tr></thead><tbody>';
    data.preview.forEach(row => {
      html += '<tr>';
      cols.forEach(c => {
        const isP = c === 'prediction';
        html += `<td${isP ? ' style="color:var(--clr-accent);font-weight:700"' : ''}>${escHtml(String(row[c]))}</td>`;
      });
      html += '</tr>';
    });
    html += '</tbody></table>';
    document.getElementById('predict-preview-wrap').innerHTML = html;
  }

  card.classList.remove('hidden');
  showToast('Submission file ready to download!', 'success');
}

function resetPredictSection() {
  document.getElementById('predict-file-input').value = '';
  document.getElementById('predict-result-card').classList.add('hidden');
  document.getElementById('predict-drop-zone').classList.remove('hidden');
  hideError('predict-error');
}

// ─────────────────────────────────────────────────────────────
//  Download actions
// ─────────────────────────────────────────────────────────────

function initResultsButtons() {
  document.getElementById('download-model-btn').addEventListener('click', () => {
    if (state.jobId) downloadFile(`/download/${state.jobId}/model`);
  });
  document.getElementById('download-report-btn').addEventListener('click', () => {
    if (state.jobId) downloadFile(`/download/${state.jobId}/report`);
  });
  document.getElementById('new-experiment-btn').addEventListener('click', () => {
    resetAll();
    goToStep(1);
  });
}

function downloadFile(path) {
  const a = document.createElement('a');
  a.href = `${API_BASE}${path}`;
  a.download = '';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

// ─────────────────────────────────────────────────────────────
//  Utilities
// ─────────────────────────────────────────────────────────────

function showError(id, msg) {
  const el = document.getElementById(id);
  if (el) { el.textContent = msg; el.classList.remove('hidden'); }
}

function hideError(id) {
  const el = document.getElementById(id);
  if (el) el.classList.add('hidden');
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function resetAll() {
  stopPolling();
  state.datasetId = null;
  state.datasetInfo = null;
  state.jobId = null;
  state.results = null;

  // Reset upload area
  document.getElementById('file-input').value = '';
  document.getElementById('file-info-card').classList.add('hidden');
  document.getElementById('drop-zone').classList.remove('hidden');

  // Hide result-specific chart cards
  ['card-feature-importance', 'card-confusion-matrix', 'card-roc-curve', 'card-predictions']
    .forEach(id => document.getElementById(id)?.classList.add('hidden'));

  // Destroy charts
  Object.values(state.activeCharts).forEach(c => c?.destroy?.());
  state.activeCharts = {};

  hideError('upload-error');
  hideError('config-error');
  hideError('training-error');
  resetPredictSection();
}

// ─────────────────────────────────────────────────────────────
//  Server health check
// ─────────────────────────────────────────────────────────────

async function checkServerHealth() {
  const banner = document.getElementById('server-banner');
  const msg    = document.getElementById('server-banner-msg');

  // Detect file:// — the page must be served through FastAPI
  if (location.protocol === 'file:') {
    msg.innerHTML =
      '<strong>Wrong URL.</strong> You opened this file directly. ' +
      'Start the backend first (<code>python main.py</code>), then open ' +
      '<a href="http://localhost:8000" style="color:#fff;text-decoration:underline">http://localhost:8000</a>.';
    banner.classList.remove('hidden');
    return;
  }

  // AbortSignal.timeout() is not universally supported; use AbortController instead.
  const controller = new AbortController();
  const tid = setTimeout(() => controller.abort(), 5000);
  try {
    const resp = await fetch(`${API_BASE}/health`, { signal: controller.signal });
    clearTimeout(tid);
    if (resp.ok) {
      banner.classList.add('hidden');   // server is up — hide any previous warning
    } else {
      throw new Error(`HTTP ${resp.status}`);
    }
  } catch (_err) {
    clearTimeout(tid);
    msg.innerHTML =
      '<strong>Backend not reachable.</strong> Start the server: ' +
      '<code>cd backend &amp;&amp; python main.py</code>, then refresh this page.';
    banner.classList.remove('hidden');
  }
}

// ─────────────────────────────────────────────────────────────
//  Bootstrap
// ─────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
  checkServerHealth();
  initUploadArea();
  initConfigStep();
  initResultsButtons();
  initPredictSection();

  // Start at step 1
  goToStep(1);
});
