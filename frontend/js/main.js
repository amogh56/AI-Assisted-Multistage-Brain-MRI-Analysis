/**
 * NeuroVision AI — Multistage Brain MRI Research Workstation Controller
 * Integrates the 10-view workstation UI (3D mesh explorer, Interactive Tumor Lens,
 * Progression Tracker, PDF generator, and Research Notebook) with live FastAPI
 * PyTorch/MONAI inference (/health, /samples, /analyze, /analyze_sample).
 */
'use strict';

const views = {
  dashboard: ['▦', 'Dashboard'],
  upload: ['⇧', 'Upload MRI'],
  workspace: ['⊞', 'MRI Analysis'],
  viewer: ['◇', '3D Viewer'],
  history: ['◷', 'Scan History'],
  reports: ['▤', 'Reports'],
  pipeline: ['≋', 'Analysis Pipeline'],
  explain: ['✧', 'Explainable AI'],
  assistant: ['✧', 'Neuro Assistant'],
  about: ['ⓘ', 'Research notebook'],
  admin: ['⚙', 'Admin Console']
};

const sidebarNavIds = ['dashboard', 'upload', 'workspace', 'viewer', 'history', 'reports'];

const stages = ['Preprocess', 'Detect', 'Segment', 'Quantify', 'Explain', 'Report'];
const defaultStageDetails = [
  'Stage 1 MRI quality gate, optional Otsu skull-stripping, 256×256 spatial standardization, and Z-score normalization.',
  'ResNet-18 binary screening + universal 4-class pathological subtyping (Glioma, Meningioma, Pituitary, No Tumor).',
  '2D U-Net generates pixel-wise tumor segmentation mask when Stage 2 flags suspicious pathology.',
  'Counts positive mask voxels × voxel spacing (Δx × Δy × Δz) to compute volume (cm³), area (cm²), and caliper diameter.',
  'Grad-CAM over ResNet-18 Layer4 maps discriminative spatial activations onto the cranial slice.',
  'Assembles diagnostic verdicts, split lens comparison, longitudinal comparison, and downloadable PDF/JSON report.'
];

const $ = (sel) => document.querySelector(sel);

const state = {
  page: 'dashboard',
  zoom: 1,
  opacity: 0.78,
  split: 0.52,
  stage: 0,
  running: false,
  yaw: 0.72,
  pitch: -0.24,
  scale: 1,
  glassBrain: true,
  autoRotate: false,
  viewerPreset: 'oblique',
  activeTopic: null,
  // Acquisition parameters
  spacingX: 1.0,
  spacingY: 1.0,
  sliceZ: 3.0,
  doSkullStrip: true,
  triageThreshold: 50,
  // Backend & User Session state
  currentUser: null,
  samples: [],
  activeSampleId: 'seg_glioma',
  activeResult: null,
  loadedImages: { raw: null, gradcam: null, mask: null, overlay: null },
  history: [],
  sessionCache: new Map(),
  previewUrl: '',
  uploadVersion: 0,
  localInspectNote: '',
  admin: {
    tab: 'overview',
    loading: false,
    loadedOnce: false,
    error: '',
    overview: null,
    system: null,
    settings: null,
    users: [],
    scans: [],
    audit: [],
    userSearch: '',
    scanFilter: 'all',
    resetUserId: null
  }
};

async function apiFetch(url, options = {}) {
  const res = await fetch(url, { credentials: 'same-origin', ...options });
  if (res.status === 401) {
    window.location.replace('/login');
    throw new Error('Session expired. Redirecting to login.');
  }
  return res;
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// ==========================================
// Navigation & Shell Initialization
// ==========================================
const navEl = $('#nav');
if (navEl) {
  navEl.innerHTML = sidebarNavIds
    .map((id) => {
      const [icon, label] = views[id];
      return (
        '<a href="#' + id + '" data-nav="' + id + '">' +
        '<span class="icon" aria-hidden="true">' + icon + '</span>' +
        '<span>' + label + '</span>' +
        '</a>'
      );
    })
    .join('');
}

function showToast(msg, type = 'info') {
  const container = $('#toast-container');
  if (!container) return;
  const toast = document.createElement('div');
  toast.className = 'toast ' + type;
  toast.textContent = (type === 'success' ? '✓ ' : type === 'error' ? '✕ ' : type === 'warning' ? '⚠ ' : 'ℹ ') + msg;
  container.appendChild(toast);
  setTimeout(() => {
    toast.remove();
  }, 3400);
}

function showLoader(msg) {
  const loader = $('#loader');
  const msgEl = $('#loader-msg');
  if (msgEl) msgEl.textContent = msg;
  if (loader) {
    loader.hidden = false;
    loader.setAttribute('aria-hidden', 'false');
  }
}

function hideLoader() {
  const loader = $('#loader');
  if (loader) {
    loader.hidden = true;
    loader.setAttribute('aria-hidden', 'true');
  }
}

// ==========================================
// Helper Render Fragments
// ==========================================
const title = (heading, sub) => '<div class="pageintro"><h1>' + heading + '</h1><p>' + sub + '</p></div>';
const head = (label, sub, action = '') => (
  '<div class="section-head"><div><h2>' + label + '</h2><p>' + sub + '</p></div>' + action + '</div>'
);
const metric = (label, value, cls, icon, subnote = '') => (
  '<div class="card metric">' +
  '<div>' +
  '<small>' + label + '</small>' +
  '<strong class="' + cls + '">' + escapeHtml(value) + '</strong>' +
  (subnote ? '<span class="subnote">' + escapeHtml(subnote) + '</span>' : '') +
  '</div>' +
  '<span aria-hidden="true" class="chip ' + cls + '">' + icon + '</span>' +
  '</div>'
);

function getActiveSummary() {
  const r = state.activeResult;
  if (!r) {
    const uname = state.currentUser ? state.currentUser.username : 'researcher';
    return {
      caseLabel: uname + ' · Ready for first MRI scan',
      valid: true,
      isTumor: false,
      verdict: 'No scan loaded',
      verdictCls: 'cyan',
      verdictIcon: '◌',
      confidenceStr: '--',
      confidenceNum: 0,
      subtype: 'Ready',
      subtypeSub: 'Upload a scan or run a benchmark',
      volumeCm3: 0,
      volumeStr: '0.000 cm³',
      volumeSub: '0.0 mm³ · 0 voxels',
      areaCm2: 0,
      diameterMm: 0,
      pixels: 0,
      centroidText: 'N/A',
      probabilities: null
    };
  }

  if (r.is_valid_mri === false) {
    return {
      caseLabel: r.filename + ' · Rejected',
      valid: false,
      isTumor: false,
      verdict: 'Rejected (Non-MRI)',
      verdictCls: 'amber',
      verdictIcon: '⚠',
      confidenceStr: 'N/A',
      confidenceNum: 0,
      subtype: 'Non-MRI Input',
      subtypeSub: r.quality_check_error || 'Blocked by Stage 1 gate',
      volumeCm3: 0,
      volumeStr: '0.000 cm³',
      volumeSub: 'Stage 1 quality gate bypass',
      areaCm2: 0,
      diameterMm: 0,
      pixels: 0,
      centroidText: 'N/A',
      probabilities: null
    };
  }

  const isTumor = Boolean(r.triage && r.triage.is_tumor_present);
  const conf = Number((r.triage && r.triage.confidence_percent) || 0);
  const vol = r.volumetry || {};
  const cls = r.classification || {};
  const subtype = cls.predicted_subtype || (isTumor ? 'Pathological Mass' : 'No Tumor');
  const subConf = cls.subtype_confidence != null ? cls.subtype_confidence + '% subtype confidence' : 'ResNet-18 triage';

  return {
    caseLabel: r.filename + ' · #' + r.analysis_id,
    valid: true,
    isTumor,
    verdict: isTumor ? ('Tumor Detected · ' + subtype) : 'No Tumor (Healthy)',
    verdictCls: isTumor ? 'red' : 'green',
    verdictIcon: isTumor ? '⊙' : '✓',
    confidenceStr: conf.toFixed(1) + '%',
    confidenceNum: conf,
    subtype,
    subtypeSub: subConf,
    volumeCm3: Number(vol.volume_cm3 || 0),
    volumeStr: Number(vol.volume_cm3 || 0).toFixed(3) + ' cm³',
    volumeSub: Number(vol.volume_mm3 || 0).toFixed(1) + ' mm³ · ' + Number(vol.pixel_count || 0).toLocaleString() + ' px',
    areaCm2: Number(vol.area_cm2 || 0),
    diameterMm: Number(vol.max_diameter_mm || 0),
    pixels: Number(vol.pixel_count || 0),
    centroidText: vol.centroid ? '(' + vol.centroid[0] + ', ' + vol.centroid[1] + ') px' : 'Non-pathological',
    probabilities: cls.probabilities || null
  };
}

function metricsRow() {
  const s = getActiveSummary();
  return (
    '<div class="metrics">' +
    metric('Diagnostic prediction', s.verdict, s.verdictCls, s.verdictIcon, s.subtypeSub) +
    metric('Triage confidence', s.confidenceStr, 'cyan', '≋', s.valid ? 'ResNet-18 calibrated posterior' : 'Safety guardrail') +
    metric('Segmented tumor volume', s.volumeStr, 'violet', '◇', s.volumeSub) +
    '</div>'
  );
}

function scanCard(name, detail, type) {
  const s = getActiveSummary();
  return (
    '<article class="scan">' +
    '<div class="scanhead"><span>' + name + '</span><span>' + detail + '</span></div>' +
    '<div class="scan-canvas-wrap" data-zoom-type="' + type + '" title="' + (type === 'lens' ? 'Drag reveal slider below' : 'Click to inspect full resolution') + '">' +
    '<canvas class="imaging' + (type === 'lens' ? ' lens' : '') + '" data-scan="' + type + '" aria-label="' + name + ' viewport" role="img"></canvas>' +
    '</div>' +
    '<div class="scanfoot">' +
    '<span>AXIAL · ' + escapeHtml(s.caseLabel) + '</span>' +
    '<span>' + (type === 'raw' ? 'Input' : type === 'mask' ? 'U-Net Overlay' : type === 'heat' ? 'Layer4 Saliency' : 'Split Compare') + '</span>' +
    '</div>' +
    '</article>'
  );
}

const scanRow = () => (
  '<div class="scans">' +
  scanCard('Original MRI', 'Input slice', 'raw') +
  scanCard('Segmentation', 'U-Net tumor overlay', 'mask') +
  scanCard('Grad-CAM', 'Activation heatmap', 'heat') +
  '</div>'
);

const sliders = () => (
  '<div class="controlbar">' +
  '<label>Zoom <input data-control="zoom" type="range" min="1" max="2.4" step="0.05" value="' + state.zoom + '"> <output id="zoom-out">' + state.zoom.toFixed(2) + '×</output></label>' +
  '<label>Overlay opacity <input data-control="opacity" type="range" min="0" max="1" step="0.02" value="' + state.opacity + '"> <output id="opacity-out">' + Math.round(state.opacity * 100) + '%</output></label>' +
  '<button type="button" id="btn-invert-contrast">' + (document.body.classList.contains('invert-mode') ? 'Standard Contrast' : 'Invert Contrast') + '</button>' +
  '</div>'
);

function pipeBlock() {
  const r = state.activeResult;
  const label = r ? (r.filename + ' · Session #' + r.analysis_id) : 'Awaiting scan';
  return (
    '<section class="pipeline">' +
    '<div class="section-head">' +
    '<div><h2>Analysis pipeline</h2><p>Live PyTorch workflow · ' + escapeHtml(label) + '</p></div>' +
    '<span id="pipe-status" class="cyan" role="status"></span>' +
    '</div>' +
    '<div class="steps" id="steps"></div>' +
    '</section>'
  );
}

function subtypeProbCard() {
  const s = getActiveSummary();
  if (!s.probabilities) return '';
  const entries = Object.entries(s.probabilities);
  if (!entries.length) return '';
  return (
    '<section class="card" style="margin-block-start:12px">' +
    '<h2>Multi-Class Subtype Probability Distribution</h2>' +
    '<p>Universal 4-Class Classifier (Glioma, Meningioma, Pituitary Tumor, Healthy Control)</p>' +
    '<div class="prob-grid">' +
    entries.map(([clsName, val]) => (
      '<div class="prob-item">' +
      '<div class="prob-head"><span>' + escapeHtml(clsName) + '</span><span class="cyan">' + Number(val).toFixed(1) + '%</span></div>' +
      '<div class="bar"><b style="--pct:' + Math.min(100, Math.max(0, Number(val))) + '%"></b></div>' +
      '</div>'
    )).join('') +
    '</div>' +
    '</section>'
  );
}

function renderEmptyStateCallout(contextLabel) {
  if (state.activeResult) return '';
  return (
    '<section class="card empty-banner">' +
    '<div>' +
    '<h2>No MRI Scan Loaded Yet</h2>' +
    '<p>' + escapeHtml(contextLabel || 'Upload a cranial MRI scan or run a sample benchmark to unlock live predictions, segmentation, 3D volumetry, and Grad-CAM.') + '</p>' +
    '</div>' +
    '<div class="actions">' +
    '<button type="button" class="primary" data-page="upload">Upload Brain MRI</button>' +
    '<button type="button" data-run>Run Benchmark MRI</button>' +
    '</div>' +
    '</section>'
  );
}

function renderFlowBar(prevPage, prevLabel, nextItems) {
  if (!state.activeResult) return '';
  return (
    '<section class="card flow-bar">' +
    '<div><strong>Clinical Workflow</strong> <small style="color:var(--muted)">Continue inspecting the active case (' + escapeHtml(getActiveSummary().caseLabel) + ')</small></div>' +
    '<div class="actions">' +
    (prevPage ? '<button type="button" data-page="' + prevPage + '">' + escapeHtml(prevLabel) + '</button>' : '') +
    nextItems.map(([pg, lbl, isPrimary]) => (
      '<button type="button"' + (isPrimary ? ' class="primary"' : '') + ' data-page="' + pg + '">' + escapeHtml(lbl) + '</button>'
    )).join('') +
    '</div>' +
    '</section>'
  );
}
function renderRejectionAlert() {
  if (!state.activeResult || state.activeResult.is_valid_mri !== false) return '';
  return (
    '<div class="alert-warn" role="alert">' +
    '<strong>⚠ Stage 1 MRI Quality Gate Rejection:</strong> ' +
    escapeHtml(state.activeResult.quality_check_error || 'File does not exhibit valid cranial brain MRI characteristics.') +
    ' Upload an authentic axial/coronal/sagittal brain MRI scan.' +
    '</div>'
  );
}

function renderImpressionHtml() {
  const r = state.activeResult;
  const s = getActiveSummary();
  if (!r) return 'Run a sample or upload a brain MRI to generate a structured diagnostic summary.';
  if (r.is_valid_mri === false) {
    return (
      '<strong class="amber">Stage 1 Quality Gate Rejection:</strong> ' +
      escapeHtml(r.quality_check_error || 'Non-MRI input detected.') +
      ' Segmentation and volumetry were safely bypassed.'
    );
  }
  if (s.isTumor && r.volumetry && r.volumetry.has_tumor) {
    return (
      'Multistage analysis identifies an intracranial lesion consistent with <strong>' + escapeHtml(s.subtype) + '</strong>. ' +
      'U-Net segmentation spans <strong>' + s.pixels.toLocaleString() + ' voxels</strong> with max planar caliper diameter <strong>' + s.diameterMm.toFixed(1) + ' mm</strong> ' +
      'and physical volume <strong>' + s.volumeStr + '</strong> (Δx=' + state.spacingX + ', Δy=' + state.spacingY + ', Δz=' + state.sliceZ + ' mm). ' +
      'ResNet-18 triage confidence is calibrated at <strong>' + s.confidenceStr + '</strong> with Grad-CAM Layer4 saliency aligned to the segmented boundary.'
    );
  }
  return (
    'Automated screening indicates <strong>No Tumor (Healthy)</strong> with <strong>' + s.confidenceStr + '</strong> calibrated confidence. ' +
    'U-Net segmentation recorded zero tumor voxels. Recommended for routine clinical verification.'
  );
}

// ==========================================
// 10 Workstation Pages
// ==========================================
function render() {
  let hashPage = location.hash.slice(1);
  if (!Object.hasOwn(views, hashPage)) hashPage = 'dashboard';
  state.page = hashPage;

  document.querySelectorAll('[data-nav]').forEach((el) => {
    const active = el.dataset.nav === state.page;
    if (active) el.setAttribute('aria-current', 'page');
    else el.removeAttribute('aria-current');
  });

  const crumbEl = $('#crumb');
  if (crumbEl) crumbEl.textContent = ' / ' + views[state.page][1];

  const headerPill = $('#header-case-pill');
  if (headerPill) {
    const s = getActiveSummary();
    headerPill.textContent = state.activeResult ? (s.subtype + ' · ' + s.volumeStr) : 'PyTorch Pipeline Ready';
  }

  const s = getActiveSummary();
  const vol = (state.activeResult && state.activeResult.volumetry) || {};

  const pages = {
    dashboard: () => (
      '<section class="hero">' +
      '<div class="hero-copy">' +
      '<div class="eyebrow">AI-ASSISTED BRAIN MRI ANALYSIS</div>' +
      '<h1>From MRI to <span>Explainable Intelligence.</span></h1>' +
      '<p>Upload or drag any brain MRI to run ResNet-18 triage, 4-class subtyping, 2D U-Net segmentation, physical volumetry, and Grad-CAM saliency.</p>' +
      '<div class="actions">' +
      '<button type="button" class="primary" data-page="upload">Upload Brain MRI</button>' +
      '<button type="button" data-run>Run Sample MRI</button>' +
      (state.activeResult ? '<button type="button" data-page="workspace">View Active Results →</button>' : '') +
      '</div>' +
      '</div>' +
      '<div class="hero-visual"><canvas data-model data-hero aria-hidden="true"></canvas></div>' +
      '</section>' +
      renderRejectionAlert() +
      head('Active Case Summary', escapeHtml(s.caseLabel), state.activeResult ? '<button type="button" data-page="workspace">Open MRI Analysis →</button>' : '') +
      metricsRow() +
      pipeBlock()
    ),

    upload: () => {
      const selectedSample = state.samples.find((item) => item.id === state.activeSampleId) || state.samples[0];
      const runSampleBtnLabel = selectedSample
        ? ('Analyze "' + (selectedSample.category || selectedSample.name) + '" Sample')
        : 'Analyze Sample';
      const sampleCardsHtml = state.samples.length
        ? state.samples.map((sample) => (
          '<button type="button" class="sample-card' + (state.activeSampleId === sample.id ? ' active' : '') + '" data-sample="' + escapeHtml(sample.id) + '" title="Click to select · Double-click to run immediately" aria-pressed="' + (state.activeSampleId === sample.id ? 'true' : 'false') + '">' +
          (sample.thumbnail ? '<img class="sample-thumb" src="' + sample.thumbnail + '" alt="' + escapeHtml(sample.name) + '">' : '<span class="sample-thumb" aria-hidden="true"></span>') +
          '<span class="sample-meta">' +
          '<strong>' + escapeHtml(sample.category || sample.name) + '</strong>' +
          '<span>' + escapeHtml(sample.description || '') + '</span>' +
          '<span>Expected: ' + escapeHtml(sample.expected || '') + '</span>' +
          '</span>' +
          '</button>'
        )).join('')
        : '<p>Loading sample cases from backend…</p>';

      return (
        title('Upload Brain MRI', 'Drop a local or web brain MRI image to start, or analyze a clinical benchmark sample.') +
        '<div class="grid2">' +
        '<section class="card stack">' +
        '<h2>Upload or Drop Scan</h2>' +
        '<div class="drop" id="drop" role="region" aria-label="MRI upload dropzone">' +
        '<div>' +
        '<strong>Drop brain MRI image here</strong>' +
        '<p>Supports local PNG/JPG/WEBP/BMP files or dragged web images · Validated by Stage 1 Brain MRI Gate</p>' +
        '<label class="button" for="file">Choose MRI file</label>' +
        '<input style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);opacity:0;pointer-events:none" type="file" id="file" accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,.nii,.nii.gz,.dcm,.dicom">' +
        '</div>' +
        '</div>' +
        '<details class="advanced-params">' +
        '<summary>Advanced Voxel &amp; Threshold Settings (Optional)</summary>' +
        '<div class="param-grid">' +
        '<div class="param-field"><label for="spacing-x">Δx Spacing (mm)</label><input id="spacing-x" type="number" min="0.1" max="5" step="0.1" value="' + state.spacingX + '"></div>' +
        '<div class="param-field"><label for="spacing-y">Δy Spacing (mm)</label><input id="spacing-y" type="number" min="0.1" max="5" step="0.1" value="' + state.spacingY + '"></div>' +
        '<div class="param-field"><label for="slice-z">Δz Thickness (mm)</label><input id="slice-z" type="number" min="0.5" max="10" step="0.5" value="' + state.sliceZ + '"></div>' +
        '</div>' +
        '<div class="param-row-inline" style="margin-block-start:10px">' +
        '<label class="checkbox-inline"><input id="chk-skull-strip" type="checkbox"' + (state.doSkullStrip ? ' checked' : '') + '> Otsu Skull-Stripping</label>' +
        '<label style="font-size:0.84rem;color:var(--muted)">Triage threshold: <strong id="thresh-read" class="cyan">' + state.triageThreshold + '%</strong> <input id="triage-thresh" type="range" min="10" max="90" step="5" value="' + state.triageThreshold + '"></label>' +
        '</div>' +
        '</details>' +
        '<div aria-live="polite" id="file-info">' + escapeHtml(state.localInspectNote || 'Ready for cranial MRI scan input.') + '</div>' +
        '<img class="preview" id="file-preview" alt="Uploaded MRI preview"' + (state.previewUrl ? ' src="' + state.previewUrl + '"' : ' hidden') + '>' +
        '</section>' +
        '<section class="card stack">' +
        '<h2>Clinical Sample Benchmarks</h2>' +
        '<p>Select a sample below and click Analyze (or double-click a sample card).</p>' +
        '<div class="sample-grid" id="samples-list">' + sampleCardsHtml + '</div>' +
        '<div class="actions">' +
        '<button type="button" class="primary" data-run id="btn-run-selected">' + escapeHtml(runSampleBtnLabel) + '</button>' +
        '</div>' +
        '</section>' +
        '</div>'
      );
    },

    workspace: () => (
      title('MRI Analysis', 'Complete diagnostic view · Active case: ' + escapeHtml(s.caseLabel)) +
      renderEmptyStateCallout() +
      renderRejectionAlert() +
      metricsRow() +
      scanRow() +
      sliders() +
      subtypeProbCard() +
      '<article class="card" style="margin-block-start:12px">' +
      '<h2>Clinical Impression &amp; Interpretation</h2>' +
      '<p>' + renderImpressionHtml() + '</p>' +
      '</article>' +
      '<section class="card" style="margin-block-start:12px">' +
      head('Interactive Tumor Lens', 'Sweep the U-Net segmentation overlay across the original MRI.') +
      '<canvas data-scan="lens" class="imaging lens" role="img" aria-label="Original MRI and U-Net segmentation comparison lens"></canvas>' +
      '<div class="controlbar">' +
      '<label>Reveal segmentation overlay <input data-control="split" type="range" min="0" max="1" step="0.01" value="' + state.split + '"></label>' +
      '</div>' +
      '</section>' +
      renderFlowBar('upload', '← Upload Another Scan', [['viewer', '3D Brain Viewer →', true], ['reports', 'Export Report →', false]])
    ),

    pipeline: () => {
      const sb = (state.activeResult && state.activeResult.stage_breakdown) || {};
      const s1 = sb.stage_1_preprocessing || {};
      const s2 = sb.stage_2_tumor_detection || {};
      const s3 = sb.stage_3_precision_segmentation || {};
      const s4 = sb.stage_4_quantitative_volumetry || {};
      const s5 = sb.stage_5_explainable_visualization || {};
      const stageRoutes = [
        ['upload', 'Open Upload Studio'],
        ['workspace', 'Inspect MRI Triage'],
        ['workspace', 'Inspect Segmentation'],
        ['viewer', 'Explore 3D Volumetry'],
        ['explain', 'Inspect Grad-CAM'],
        ['reports', 'Open Reports']
      ];
      const liveCards = [
        s1.status ? ('Status: ' + s1.status + (s1.reason ? ' — ' + s1.reason : '')) : (s1.skull_stripped != null ? ('Skull-stripped: ' + s1.skull_stripped + ' · Target: ' + (s1.target_size || [256, 256]).join('×') + ' · Norm: ' + (s1.normalization || 'z_score')) : defaultStageDetails[0]),
        s2.result ? ('Model: ' + s2.model + ' · Result: ' + s2.result + ' (' + s2.confidence_percent + '%) · Subtype: ' + s.subtype) : (s2.status || defaultStageDetails[1]),
        s3.model ? ('Model: ' + s3.model + ' · Status: ' + s3.status + ' · Tumor pixels: ' + Number(s3.tumor_pixels || 0).toLocaleString()) : (s3.status || defaultStageDetails[2]),
        s4.tumor_volume_cm3 != null ? ('Volume: ' + Number(s4.tumor_volume_cm3).toFixed(4) + ' cm³ · Area: ' + Number(s4.surface_area_cm2 || 0).toFixed(2) + ' cm² · Caliper: ' + Number(s4.max_diameter_mm || 0).toFixed(1) + ' mm') : (s4.status || defaultStageDetails[3]),
        s5.method ? ('Method: ' + s5.method + ' (' + s5.target_layer + ') · Overlay generated: ' + Boolean(s5.heatmap_overlay)) : (s5.status || defaultStageDetails[4]),
        'Active Session #' + (state.activeResult ? state.activeResult.analysis_id : 'pending') + ' synchronized across Dashboard, Lens, 3D Explorer & Reports.'
      ];

      return (
        title('Live Analysis Pipeline', 'Stage-by-stage execution breakdown from MRI ingestion to explainable report.') +
        '<div class="actions">' +
        '<button type="button" class="primary" data-run>Run benchmark MRI</button>' +
        '<button type="button" data-page="upload">Upload new scan</button>' +
        '<button type="button" data-page="workspace">Open MRI Analysis</button>' +
        '</div>' +
        pipeBlock() +
        '<div class="grid2" style="margin-block-start:14px">' +
        stages.map((stageName, i) => (
          '<article class="card stack">' +
          '<h3>Stage ' + (i + 1) + ' · ' + stageName + '</h3>' +
          '<p>' + escapeHtml(liveCards[i]) + '</p>' +
          '<div class="actions"><button type="button" data-page="' + stageRoutes[i][0] + '">' + stageRoutes[i][1] + ' →</button></div>' +
          '</article>'
        )).join('') +
        '</div>'
      );
    },

    viewer: () => (
      title('3D Brain Tumor Explorer', 'Interactive anatomical cerebral reconstruction showing hemispheres, temporal lobes, cerebellum, brainstem, and lesion location.') +
      renderEmptyStateCallout('Showing an anatomical brain reference model. Upload or run a scan to map the segmented tumor lesion in 3D.') +
      '<div class="grid2">' +
      '<section class="card">' +
      '<div class="actions" style="margin-block-end:10px">' +
      '<button type="button" data-view3d="oblique" class="' + (state.viewerPreset === 'oblique' ? 'primary' : '') + '">3/4 Oblique</button>' +
      '<button type="button" data-view3d="axial" class="' + (state.viewerPreset === 'axial' ? 'primary' : '') + '">Axial (Top)</button>' +
      '<button type="button" data-view3d="sagittal" class="' + (state.viewerPreset === 'sagittal' ? 'primary' : '') + '">Sagittal (Side)</button>' +
      '<button type="button" data-view3d="coronal" class="' + (state.viewerPreset === 'coronal' ? 'primary' : '') + '">Coronal (Front)</button>' +
      '<button type="button" id="toggle-glass" class="' + (state.glassBrain ? 'primary' : '') + '">' + (state.glassBrain ? 'Cortex: Glass X-Ray' : 'Cortex: Solid Anatomy') + '</button>' +
      '</div>' +
      '<canvas class="viewer3d" data-model aria-label="Rotatable 3D brain anatomy with cerebral hemispheres, temporal lobes, cerebellum, brainstem, and lesion reconstruction" tabindex="0"></canvas>' +
      '<p>Drag with pointer or press arrow keys to rotate · Switch between translucent Glass X-Ray and Solid Anatomy views.</p>' +
      '<div class="controlbar">' +
      '<label>Zoom <input data-control="scale" type="range" min="0.65" max="1.8" step="0.05" value="' + state.scale + '"> <output id="scale-out">' + state.scale.toFixed(2) + '×</output></label>' +
      '<label>Lesion opacity <input data-control="opacity" type="range" min="0" max="1" step="0.02" value="' + state.opacity + '"> <output id="opacity-out">' + Math.round(state.opacity * 100) + '%</output></label>' +
      '<button type="button" id="toggle-spin">' + (state.autoRotate ? 'Pause Spin' : 'Auto-Rotate') + '</button>' +
      '<button type="button" id="reset3d">Reset view</button>' +
      '</div>' +
      '</section>' +
      '<section class="card stack">' +
      '<h2>Volumetric Reconstruction</h2>' +
      '<p>Active Case: <strong>' + escapeHtml(s.caseLabel) + '</strong></p>' +
      metric('Segmented tumor volume', s.volumeStr, 'violet', '◇', s.volumeSub) +
      metric('Planar area & caliper', s.areaCm2.toFixed(2) + ' cm²', 'cyan', '⊙', 'Max diameter: ' + s.diameterMm.toFixed(1) + ' mm · Centroid: ' + s.centroidText) +
      '<p>Anatomical landmarks rendered: Left &amp; Right Cerebral Hemispheres, Longitudinal Fissure, Sylvian Sulcus, Temporal Lobes, Folia-striated Cerebellum, and Pons/Brainstem. ' +
      (s.isTumor && s.volumeCm3 > 0 ? 'Focal segmented mass (' + s.volumeStr + ') is rendered inside the cranial hemisphere.' : 'No neoplasm detected; healthy brain anatomy rendered.') + '</p>' +
      '<div class="actions">' +
      '<button type="button" data-page="workspace">← MRI Analysis</button>' +
      '<button type="button" class="primary" data-page="reports">Open Report →</button>' +
      '</div>' +
      '</section>' +
      '</div>'
    ),

    explain: () => (
      title('Explainable AI (Grad-CAM)', 'Compare the U-Net segmentation boundary directly against ResNet-18 Layer4 saliency.') +
      renderEmptyStateCallout('Upload a brain MRI scan or run a benchmark to inspect Grad-CAM heatmaps alongside U-Net tumor masks.') +
      renderRejectionAlert() +
      '<div class="grid2">' +
      scanCard('Segmentation Mask', 'U-Net localization + caliper', 'mask') +
      scanCard('Grad-CAM Heatmap', 'ResNet-18 Layer4 activation', 'heat') +
      '</div>' +
      sliders() +
      '<article class="card">' +
      '<h2>Clinical Impression &amp; Interpretation</h2>' +
      '<p>' + renderImpressionHtml() + '</p>' +
      '<p>Warmer regions (red/yellow) highlight spatial regions exerting the strongest positive gradient contribution toward the triage score, allowing verification that classifier decisions focus inside the cranial tumor mass.</p>' +
      '</article>' +
      renderFlowBar('viewer', '← 3D Viewer', [['workspace', 'MRI Analysis', false], ['reports', 'Generate PDF Report →', true]])
    ),

    history: () => {
      const baselineDefault = state.history.length > 1 ? state.history[1].volumeCm3 : 0;
      const currentDefault = s.volumeCm3 > 0 ? s.volumeCm3 : (state.history.length ? state.history[0].volumeCm3 : 0);
      const activeId = state.activeResult && state.activeResult.analysis_id;
      const rowsHtml = state.history.length
        ? state.history.map((item) => {
          const isCurrent = activeId && item.id === activeId;
          return (
            '<tr>' +
            '<td><strong>' + escapeHtml(item.filename) + '</strong><small>#' + escapeHtml(item.id) + '</small></td>' +
            '<td>' + escapeHtml(new Date(item.timestamp).toLocaleString()) + '</td>' +
            '<td><span class="' + (item.valid === false ? 'amber' : item.isTumor ? 'red' : 'green') + '">' + escapeHtml(item.subtype) + '</span></td>' +
            '<td>' + (item.valid === false ? 'N/A' : Number(item.confidence).toFixed(1) + '%') + '</td>' +
            '<td>' + Number(item.volumeCm3).toFixed(3) + ' cm³</td>' +
            '<td>' +
            '<button type="button" class="' + (isCurrent ? 'primary' : '') + '" data-load-run="' + escapeHtml(item.id) + '">' + (isCurrent ? 'Active · Open' : 'Open case') + '</button>' +
            '</td>' +
            '</tr>'
          );
        }).join('')
        : '<tr><td colspan="6">No scans saved on this account yet. <button type="button" data-page="upload">Upload MRI</button> or <button type="button" class="primary" data-run>Run benchmark</button> to build your history.</td></tr>';

      return (
        title('Scan History & Progression', 'Account-isolated MRI scan archive and longitudinal tumor volume tracker.') +
        '<section class="card">' +
        '<h2>Tumor Progression Tracker</h2>' +
        '<p>Compare baseline vs follow-up lesion volumes in cm³.</p>' +
        '<div class="grid2">' +
        ['Baseline scan', 'Follow-up scan'].map((lbl, i) => (
          '<div>' +
          '<label>' + lbl + ' <input id="volume' + i + '" type="range" min="0" max="40" step="0.1" value="' + Number((i ? currentDefault : baselineDefault).toFixed(1)) + '"></label> ' +
          '<output id="read' + i + '"></output>' +
          '<div class="bar"><b id="bar' + i + '"></b></div>' +
          '</div>'
        )).join('') +
        '</div>' +
        '<div class="grid2" style="margin-block-start:12px">' +
        '<div><small>Absolute volume change</small><strong class="cyan" id="difference">0.0 cm³</strong></div>' +
        '<div><small>Relative percentage delta</small><strong class="violet" id="percent">0.0%</strong></div>' +
        '</div>' +
        '</section>' +
        '<section class="card" style="margin-block-start:14px">' +
        head('Recent Analysis Sessions', 'Saved exclusively for account: ' + escapeHtml(state.currentUser ? state.currentUser.username : '--'), '<button type="button" id="clear-history"' + (state.history.length ? '' : ' disabled') + '>Clear history</button>') +
        '<div class="tablewrap" tabindex="0" role="region" aria-label="Recent MRI analysis history">' +
        '<table>' +
        '<thead><tr><th scope="col">Scan</th><th scope="col">Timestamp</th><th scope="col">Finding</th><th scope="col">Confidence</th><th scope="col">Volume</th><th scope="col">Action</th></tr></thead>' +
        '<tbody>' + rowsHtml + '</tbody>' +
        '</table>' +
        '</div>' +
        '</section>'
      );
    },

    reports: () => {
      const r = state.activeResult;
      const metricsRows = [
        ['Analysis ID', r ? r.analysis_id : '--'],
        ['Source Filename', r ? r.filename : '--'],
        ['Stage 1 MRI Quality Gate', !r ? '--' : r.is_valid_mri === false ? 'REJECTED (Non-MRI)' : 'PASSED'],
        ['Triage Decision (ResNet-18)', r && r.triage ? r.triage.decision : '--'],
        ['Predicted Subtype (4-Class)', r ? (s.subtype + (r.classification ? ' (' + r.classification.subtype_confidence + '%)' : '')) : '--'],
        ['Segmented Tumor Pixels', r ? (s.pixels.toLocaleString() + ' voxels') : '--'],
        ['Segmented Area', r ? (s.areaCm2.toFixed(3) + ' cm² (' + Number(vol.area_mm2 || 0).toFixed(1) + ' mm²)') : '--'],
        ['Estimated Physical Volume', r ? (s.volumeStr + ' (' + Number(vol.volume_mm3 || 0).toFixed(1) + ' mm³)') : '--'],
        ['Max Caliper Diameter', r ? (s.diameterMm.toFixed(2) + ' mm') : '--'],
        ['Tumor Centroid', r ? s.centroidText : '--']
      ];

      return (
        title('Diagnostic Reports & Export', 'Export print-ready PDF summaries, print executive sheets, or copy structured JSON.') +
        renderEmptyStateCallout('Run an MRI scan or benchmark case first to generate downloadable PDF, print, and JSON reports.') +
        '<div class="grid2">' +
        '<article class="card stack">' +
        '<h2>Executive Report Summary</h2>' +
        '<p>' + renderImpressionHtml() + '</p>' +
        '<div class="actions">' +
        '<button type="button" class="primary" id="pdf">Download PDF Report</button>' +
        '<button type="button" id="btn-print-report">Print Report</button>' +
        '<button type="button" id="btn-copy-json">Copy JSON</button>' +
        '</div>' +
        '</article>' +
        '<article class="card">' +
        '<h2>Structured Morphometric Parameters</h2>' +
        '<div class="tablewrap" tabindex="0" role="region" aria-label="Morphometric report summary">' +
        '<table>' +
        '<thead><tr><th scope="col">Parameter</th><th scope="col">Measured Value</th></tr></thead>' +
        '<tbody>' +
        metricsRows.map(([k, v]) => '<tr><td>' + k + '</td><td class="mono">' + escapeHtml(v) + '</td></tr>').join('') +
        '</tbody>' +
        '</table>' +
        '</div>' +
        '</article>' +
        '</div>'
      );
    },

    assistant: () => {
      const sNote = state.activeResult
        ? ('Active scan: ' + s.caseLabel + ' → ' + s.verdict + ' (' + s.confidenceStr + '), Volume ' + s.volumeStr + '.')
        : 'No scan loaded yet — run a benchmark or upload a brain MRI to inspect live predictions.';
      const topicKeys = Object.keys(answers);
      const selectedTopicIdx = state.activeTopic != null ? state.activeTopic : 0;
      const answerText = answers[topicKeys[selectedTopicIdx]] || 'Choose a topic above to inspect methodology details.';
      return (
        title('Neuro Assistant', 'Explore how each deep-learning module computes detection, segmentation, volumetry, and Grad-CAM.') +
        '<section class="card stack">' +
        '<p class="cyan">' + escapeHtml(sNote) + '</p>' +
        '<div class="actions" id="topics">' +
        topicKeys.map((q, i) => (
          '<button type="button" data-topic="' + i + '" class="' + (selectedTopicIdx === i ? 'primary' : '') + '" aria-pressed="' + (selectedTopicIdx === i ? 'true' : 'false') + '">' + escapeHtml(q) + '</button>'
        )).join('') +
        '</div>' +
        '<p id="answer" aria-live="polite">' + escapeHtml(answerText) + '</p>' +
        '<div class="actions">' +
        '<button type="button" class="primary" data-page="upload">Upload Brain MRI</button>' +
        '<button type="button" data-page="pipeline">Open Analysis Pipeline</button>' +
        '<button type="button" data-page="about">Open Research Notebook</button>' +
        '</div>' +
        '</section>'
      );
    },

    about: () => title('Research notebook', 'Literature survey, methodology, interactive voxel calculator & Figure 3.1 architecture.') + researchNotebook(),

    admin: () => renderAdminConsolePage()
  };

  const outlet = $('#content');
  if (outlet) {
    outlet.innerHTML = pages[state.page]();
  }
  bindPageHandlers();
  drawAllCanvases();
  paintPipeline();
}

const answers = {
  'How does Stage 1 validation work?': 'Stage 1 validates border luminance, grayscale saturation balance, and brain parenchyma characteristics before running deep learning so accidental photos, documents, or screenshots are rejected cleanly without false tumor alerts.',
  'How are Triage and Subtyping combined?': 'Whole-head normalized tensors feed both our binary ResNet-18 triage network (Tumor vs Healthy) and our universal 4-class ResNet-18 classifier (Glioma, Meningioma, Pituitary Tumor, No Tumor) with hierarchical verdict consistency.',
  'What does U-Net segmentation compute?': 'When pathology is detected, the 2D U-Net produces a 256×256 binary mask locating lesion margins, from which OpenCV extracts the bounding box, max diagonal caliper diameter (mm), and spatial centroid.',
  'How is tumor volume (cm³) calculated?': 'Physical volume equals segmented pixel count multiplied by voxel spacing (Δx × Δy × Δz mm³) divided by 1,000. You can adjust slice thickness and voxel spacing dynamically inside Upload Studio.',
  'What does Grad-CAM show?': 'Grad-CAM backpropagates gradients into ResNet-18 Layer4 feature maps to reveal which anatomical pixels contributed most strongly to the tumor prediction score.'
};

// ==========================================
// Real Image Canvas + 3D Brain Mesh Engine
// ==========================================
const synthBrainCanvas = document.createElement('canvas');
synthBrainCanvas.width = synthBrainCanvas.height = 256;
let synthDrawn = false;

function drawSyntheticFallback() {
  if (synthDrawn) return;
  synthDrawn = true;
  const ctx = synthBrainCanvas.getContext('2d');
  const n = synthBrainCanvas.width;
  const img = ctx.createImageData(n, n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const x = (i / n) * 2 - 1;
      const y = (j / n) * 2 - 1;
      const a = Math.atan2(y, x);
      const r = Math.hypot(x / 0.84, y / 0.92);
      const noise = ((Math.sin(i * 127.1 + j * 311.7) * 43758.5453) % 1) * 8;
      let v = 4 + noise * 0.25;
      if (r < 1.03 && r > 0.99) v = 92 + noise;
      else if (r <= 0.94) {
        const fold = Math.sin(a * 22 + r * 35) + 0.5 * Math.cos(x * 36 - y * 24);
        v = 115 + 20 * Math.cos(r * 4.5) - Math.max(0, fold - 0.2) * 40 + noise;
      }
      const k = (j * n + i) * 4;
      img.data.set([v * 0.95, v, v * 1.07, 255], k);
    }
  }
  ctx.putImageData(img, 0, 0);
}

function getCanvasCtx(el) {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(el.clientWidth * ratio);
  const h = Math.round(el.clientHeight * ratio);
  if (!w || !h) return null;
  if (el.width !== w || el.height !== h) {
    el.width = w;
    el.height = h;
  }
  return el.getContext('2d');
}

function drawReticle(c, w, h, labelLeft = 'L', labelRight = 'R') {
  c.strokeStyle = 'rgba(107, 145, 178, 0.35)';
  c.lineWidth = 1;
  for (const x of [w * 0.085, w * 0.915]) {
    for (const y of [h * 0.12, h * 0.88]) {
      const dx = x < w / 2 ? 1 : -1;
      const dy = y < h / 2 ? 1 : -1;
      c.beginPath();
      c.moveTo(x + dx * 12, y);
      c.lineTo(x, y);
      c.lineTo(x, y + dy * 12);
      c.stroke();
    }
  }
  c.font = '12px JetBrains Mono, monospace';
  c.fillStyle = '#9cafca';
  c.fillText(labelLeft, w * 0.055, h * 0.53);
  c.fillText(labelRight, w * 0.925, h * 0.53);
}

function drawScanCanvas(el) {
  const c = getCanvasCtx(el);
  if (!c) return;
  const w = el.width;
  const h = el.height;
  const kind = el.dataset.scan;

  c.fillStyle = '#050910';
  c.fillRect(0, 0, w, h);

  const rawImg = state.loadedImages.raw;
  const overlayImg = state.loadedImages.overlay;
  const heatImg = state.loadedImages.gradcam;
  const size = Math.min(w, h) * 0.92 * state.zoom;

  c.save();
  c.translate(w / 2, h / 2);

  if (rawImg && rawImg.complete && rawImg.naturalWidth > 0) {
    const aspect = rawImg.naturalWidth / rawImg.naturalHeight;
    const drawW = aspect >= 1 ? size : size * aspect;
    const drawH = aspect >= 1 ? size / aspect : size;

    if (kind === 'raw') {
      c.drawImage(rawImg, -drawW / 2, -drawH / 2, drawW, drawH);
    } else if (kind === 'mask') {
      c.drawImage(rawImg, -drawW / 2, -drawH / 2, drawW, drawH);
      if (overlayImg && overlayImg.complete && state.opacity > 0) {
        c.globalAlpha = state.opacity;
        c.drawImage(overlayImg, -size / 2, -size / 2, size, size);
        c.globalAlpha = 1;
      }
    } else if (kind === 'heat') {
      if (heatImg && heatImg.complete) {
        c.drawImage(rawImg, -drawW / 2, -drawH / 2, drawW, drawH);
        c.globalAlpha = Math.max(0.25, state.opacity);
        c.drawImage(heatImg, -size / 2, -size / 2, size, size);
        c.globalAlpha = 1;
      } else {
        c.drawImage(rawImg, -drawW / 2, -drawH / 2, drawW, drawH);
      }
    } else if (kind === 'lens') {
      c.drawImage(rawImg, -drawW / 2, -drawH / 2, drawW, drawH);
      c.beginPath();
      const splitX = w * state.split - w / 2;
      c.rect(splitX, -h / 2, w - splitX, h);
      c.clip();
      if (overlayImg && overlayImg.complete) {
        c.drawImage(overlayImg, -size / 2, -size / 2, size, size);
      }
    }
  } else {
    drawSyntheticFallback();
    c.drawImage(synthBrainCanvas, -size / 2, -size / 2, size, size);
  }

  c.restore();

  if (kind === 'lens') {
    const divX = w * state.split;
    c.fillStyle = '#51e2ef';
    c.fillRect(divX - 1, 0, 2, h);
    c.font = '600 12px Inter, sans-serif';
    c.fillStyle = '#edf4ff';
    c.fillText('ORIGINAL', 14, 22);
    c.fillStyle = '#51e2ef';
    c.fillText('U-NET SEGMENTATION', Math.max(110, w - 155), 22);
  }

  drawReticle(c, w, h);
}

// Interactive 3D Anatomical Brain Mesh + Tumor Reconstruction
function faceNormal(pts) {
  if (pts.length === 3) {
    const [a, b, c] = pts;
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
  }
  const [a, b, c, d] = pts;
  const ux = c[0] - a[0], uy = c[1] - a[1], uz = c[2] - a[2];
  const vx = d[0] - b[0], vy = d[1] - b[1], vz = d[2] - b[2];
  return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
}

function meshFaces(sampleFn, rows, columns, color, anchor, part) {
  const grid = Array.from({ length: rows + 1 }, (_, i) => {
    const lat = (i / rows - 0.5) * Math.PI;
    return Array.from({ length: columns }, (_, j) => sampleFn(lat, (j / columns) * 2 * Math.PI));
  });
  const faces = [];
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < columns; j++) {
      const next = (j + 1) % columns;
      const nodes = [grid[i][j], grid[i + 1][j], grid[i + 1][next], grid[i][next]];
      let pts = nodes.map((n) => n.pt);
      const nrm = faceNormal(pts);
      const len = Math.hypot(nrm[0], nrm[1], nrm[2]);
      if (len < 1e-6) continue;
      const cx = (pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) * 0.25 - anchor[0];
      const cy = (pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) * 0.25 - anchor[1];
      const cz = (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]) * 0.25 - anchor[2];
      if (nrm[0] * cx + nrm[1] * cy + nrm[2] * cz < 0) {
        pts = [pts[0], pts[3], pts[2], pts[1]];
      }
      const crease = (nodes[0].crease + nodes[1].crease + nodes[2].crease + nodes[3].crease) * 0.25;
      faces.push({ points: pts, color, crease, part });
    }
  }
  return faces;
}

function cortex(side, lat, lon) {
  const ux = Math.cos(lat) * Math.cos(lon); // +1 outer lateral, -1 medial midline
  const uy = Math.sin(lat);                 // +1 superior, -1 inferior
  const uz = Math.cos(lat) * Math.sin(lon); // +1 anterior frontal, -1 posterior occipital

  // Lateral width: convex outer wall, flat medial falx wall near longitudinal fissure
  const widthProfile = 0.62 * (1 - 0.16 * uz * uz - 0.10 * Math.max(0, uz));
  let X = ux >= 0 ? (0.024 + widthProfile * ux) : (0.024 + 0.012 * ux);

  // Dorsal arch & ventral anatomical landmarks (orbital base, temporal lobe, tentorium)
  let Y = 0.56 * uy + 0.055 * (1 - uz * uz) * Math.max(0, uy);
  let Z = 0.96 * uz + 0.045 * uy;

  // Frontal pole gentle slope & raised orbital floor
  const orbitalFloor = Math.max(0, uz - 0.15) * Math.max(0, -uy);
  Y += 0.22 * orbitalFloor;
  Y -= 0.07 * Math.max(0, uz - 0.45) * Math.max(0, uy);

  // Projecting Temporal Lobe & Sylvian Fissure (lateral sulcus)
  const tempMask = Math.exp(-((uz - 0.06) ** 2) / 0.18) * Math.exp(-((uy + 0.44) ** 2) / 0.17) * Math.max(0, ux);
  X += 0.08 * tempMask;
  Z += 0.06 * tempMask;
  Y -= 0.17 * tempMask;

  // Occipital tentorial arch lifting underside above the cerebellum
  Y += 0.36 * Math.max(0, -uz - 0.15) * Math.max(0, -uy);

  // Sylvian fissure (lateral sulcus) slicing cleanly between frontal/parietal & temporal lobes
  const sylvianY = -0.14 + 0.11 * (0.35 - uz);
  const sylvian = Math.exp(-((uy - sylvianY) ** 2) / 0.007) * Math.exp(-((uz - 0.10) ** 2) / 0.15) * Math.max(0, ux - 0.22);
  X -= 0.095 * sylvian;

  // Domain-warped ridged gyri and sulcal valleys
  const wx = ux + 0.25 * Math.sin(3.6 * uy + 2.9 * uz);
  const wy = uy + 0.25 * Math.sin(3.4 * uz + 3.1 * ux);
  const wz = uz + 0.25 * Math.sin(3.5 * ux + 2.6 * uy);
  const g1 = 1 - Math.abs(Math.sin(7.2 * wz + 4.4 * wy + 1.8 * Math.sin(4.8 * wx)));
  const g2 = 1 - Math.abs(Math.sin(9.6 * wy - 5.8 * wz + 1.6 * Math.cos(5.9 * wx)));
  const gyrus = Math.pow(0.58 * g1 + 0.42 * g2, 1.3);
  const foldMask = ux >= 0 ? 1.0 : 0.35;
  const bump = 0.038 * foldMask * (gyrus - 0.45);

  X += ux * bump;
  Y += uy * bump;
  Z += uz * bump;

  return {
    pt: [side * X, -Y, Z],
    crease: Math.max(0.05, Math.min(1, gyrus - 0.8 * sylvian))
  };
}

function cerebellum(side, lat, lon) {
  const ux = Math.cos(lat) * Math.cos(lon);
  const uy = Math.sin(lat);
  const uz = Math.cos(lat) * Math.sin(lon);
  const folia = 1 - Math.abs(Math.sin(24 * lat + 0.8 * Math.sin(lon * 2)));
  const r = 0.012 * (folia - 0.5);
  return {
    pt: [
      side * (0.20 + (0.235 + r) * ux),
      0.42 - (0.185 + r) * uy,
      -0.54 + (0.27 + r) * uz
    ],
    crease: 0.3 + 0.7 * folia
  };
}

function brainstem(lat, lon) {
  const uy = Math.sin(lat);
  const band = Math.cos(lat);
  const pons = 0.055 * Math.exp(-((uy + 0.10) ** 2) / 0.14);
  const w = band * (0.115 + pons * 0.6);
  const Y = -0.50 + 0.32 * uy; // goes from -0.18 down to -0.82
  return {
    pt: [
      w * Math.cos(lon),
      -Y,
      -0.21 + pons - 0.05 * (-uy) + w * Math.sin(lon)
    ],
    crease: 0.82
  };
}

function buildLesionMesh() {
  const s = getActiveSummary();
  const vol = (state.activeResult && state.activeResult.volumetry) || {};
  const radiusScale = s.volumeCm3 > 0 ? Math.min(1.45, Math.max(0.68, Math.cbrt(s.volumeCm3 / 8))) : 1.0;
  // Map segmented 2D MRI centroid inside cerebral hemisphere boundaries
  let cx = 0.34;
  let cy = -0.14;
  let cz = 0.18;
  if (vol.centroid) {
    cx = Math.max(-0.46, Math.min(0.46, ((vol.centroid[0] / 256) - 0.5) * 0.82));
    if (Math.abs(cx) < 0.12) cx = cx >= 0 ? 0.22 : -0.22;
    cy = Math.max(-0.34, Math.min(0.18, ((vol.centroid[1] / 256) - 0.5) * 0.55));
  }

  return meshFaces((lat, lon) => {
    const r = (1 + 0.11 * Math.sin(lon * 5 + lat) + 0.08 * Math.cos(lat * 5 - lon * 3)) * radiusScale;
    return {
      pt: [
        cx + 0.13 * r * Math.cos(lat) * Math.cos(lon),
        cy + 0.14 * r * Math.sin(lat),
        cz + 0.15 * r * Math.cos(lat) * Math.sin(lon)
      ],
      crease: 0.9
    };
  }, 16, 30, [255, 74, 118], [cx, cy, cz], 'lesion');
}

const subcorticalMesh = [
  ...meshFaces((lat, lon) => cerebellum(1, lat, lon), 18, 32, [132, 152, 206], [0.20, 0.42, -0.54], 'cerebellum'),
  ...meshFaces((lat, lon) => cerebellum(-1, lat, lon), 18, 32, [132, 152, 206], [-0.20, 0.42, -0.54], 'cerebellum'),
  ...meshFaces(brainstem, 14, 20, [162, 178, 214], [0.0, 0.50, -0.21], 'brainstem')
];

let brainMesh = [
  ...meshFaces((lat, lon) => cortex(1, lat, lon), 38, 64, [154, 184, 232], [0.25, 0.0, 0.0], 'cortex'),
  ...meshFaces((lat, lon) => cortex(-1, lat, lon), 38, 64, [154, 184, 232], [-0.25, 0.0, 0.0], 'cortex'),
  ...subcorticalMesh
];
let realPialLoaded = false;

async function loadRealPialMesh() {
  if (realPialLoaded) return;
  try {
    const res = await fetch('/static/assets/pial_brain.json');
    if (!res.ok) return;
    const data = await res.json();
    if (!data || !Array.isArray(data.verts) || !Array.isArray(data.faces)) return;

    const invScale = 0.92 / (data.scale || 1000);
    const verts = [];
    for (let i = 0; i < data.verts.length; i += 3) {
      verts.push([data.verts[i] * invScale, data.verts[i + 1] * invScale, data.verts[i + 2] * invScale]);
    }
    const ao = Array.isArray(data.ao) ? data.ao : [];
    const cortexTris = [];
    const cortexColor = [154, 184, 232];
    for (let i = 0; i < data.faces.length; i += 3) {
      const i0 = data.faces[i], i1 = data.faces[i + 1], i2 = data.faces[i + 2];
      const p0 = verts[i0], p1 = verts[i1], p2 = verts[i2];
      if (!p0 || !p1 || !p2) continue;
      const c = ((ao[i0] ?? 65) + (ao[i1] ?? 65) + (ao[i2] ?? 65)) / 300;
      cortexTris.push({ points: [p0, p1, p2], color: cortexColor, crease: c, part: 'cortex' });
    }
    if (cortexTris.length > 0) {
      brainMesh = [...cortexTris, ...subcorticalMesh];
      realPialLoaded = true;
      drawAllCanvases();
    }
  } catch (err) {
    console.warn('[NeuroVision] Pial mesh fallback active:', err);
  }
}

function drawModelCanvas(el) {
  const ctx = getCanvasCtx(el);
  if (!ctx) return;
  const hero = el.hasAttribute('data-hero');
  const w = el.width;
  const h = el.height;
  const unit = Math.min(w, h) * (hero ? 0.43 : 0.40) * (hero ? 1 : state.scale);
  const angle = hero ? 0.72 : state.yaw;
  const elev = hero ? -0.24 : state.pitch;
  const glass = hero ? true : state.glassBrain;
  const ca = Math.cos(angle);
  const sa = Math.sin(angle);
  const ce = Math.cos(elev);
  const se = Math.sin(elev);
  const centerX = w * (hero ? 0.54 : 0.5);
  const centerY = h * 0.46;

  function rotate([x, y, z]) {
    const horizontal = x * ca + z * sa;
    const depth = z * ca - x * sa;
    return [horizontal, y * ce - depth * se, y * se + depth * ce];
  }

  function prepareFaces(mesh, includeBackFaces) {
    const list = [];
    for (const { points, color, crease, part } of mesh) {
      const turned = points.map(rotate);
      const nrm = faceNormal(turned);
      const len = Math.hypot(nrm[0], nrm[1], nrm[2]);
      if (len < 1e-6) continue;
      const nzNorm = nrm[2] / len;
      if (!includeBackFaces && nzNorm <= 0) continue;

      const facing = nzNorm >= 0 ? 1 : -1;
      const keyLight = Math.max(0, ((-0.38 * nrm[0] - 0.58 * nrm[1] + 0.72 * nrm[2]) * facing) / len);
      const rim = Math.pow(1 - Math.abs(nzNorm), 2.1);
      const ao = part === 'cortex' ? (0.36 + 0.72 * crease) : part === 'cerebellum' ? (0.45 + 0.62 * crease) : 0.85;
      const spec = part === 'lesion' ? 0.35 * Math.pow(keyLight, 6) : 0.16 * Math.pow(keyLight, 8) * crease;
      const shade = ao * (0.42 + 0.68 * keyLight) + rim * (glass ? 0.42 : 0.16) + spec;
      let depthSum = 0;
      for (let k = 0; k < turned.length; k++) depthSum += turned[k][2];

      list.push({
        turned,
        color,
        shade,
        nzNorm,
        rim,
        part,
        depth: depthSum / turned.length
      });
    }
    list.sort((a, b) => a.depth - b.depth);
    return list;
  }

  const activeTheme = document.documentElement.dataset.theme || 'light';
  const isLightTheme = activeTheme === 'light';
  const rimTint = activeTheme === 'emerald'
    ? [30, 125, 105]
    : activeTheme === 'violet'
      ? [115, 65, 145]
      : isLightTheme
        ? [10, 48, 72]
        : [45, 95, 110];

  function renderFaceList(list, alpha, isLesion) {
    for (const { turned, color, shade, rim } of list) {
      ctx.beginPath();
      ctx.moveTo(centerX + turned[0][0] * unit, centerY + turned[0][1] * unit);
      for (let k = 1; k < turned.length; k++) {
        ctx.lineTo(centerX + turned[k][0] * unit, centerY + turned[k][1] * unit);
      }
      ctx.closePath();

      const base = isLightTheme && !isLesion ? [color[0] * 0.72, color[1] * 0.76, color[2] * 0.80] : color;
      const r = Math.min(255, Math.round(base[0] * shade + (glass && !isLesion ? rim * rimTint[0] : 0)));
      const g = Math.min(255, Math.round(base[1] * shade + (glass && !isLesion ? rim * rimTint[1] : 0)));
      const b = Math.min(255, Math.round(base[2] * shade + (glass && !isLesion ? rim * rimTint[2] : 0)));
      const fill = 'rgb(' + r + ',' + g + ',' + b + ')';
      ctx.globalAlpha = typeof alpha === 'function' ? alpha(rim) : alpha;
      ctx.fillStyle = fill;
      ctx.fill();
      if (isLesion || !glass || turned.length === 4) {
        ctx.strokeStyle = isLesion ? 'rgba(255, 165, 190, 0.7)' : fill;
        ctx.lineWidth = isLesion ? 0.6 : 0.45;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  }

  ctx.clearRect(0, 0, w, h);

  const s = getActiveSummary();
  const showLesion = hero || (s.isTumor && s.volumeCm3 > 0 && state.opacity > 0);
  const lesionAlpha = hero ? 0.88 : state.opacity;

  if (glass) {
    // 1. Subtle back shell of brain
    const allBrain = prepareFaces(brainMesh, true);
    renderFaceList(allBrain.filter((f) => f.nzNorm <= 0), 0.16, false);

    // 2. Glowing tumor mass inside brain
    if (showLesion) {
      const lesionFaces = prepareFaces(buildLesionMesh(), false);
      renderFaceList(lesionFaces, lesionAlpha, true);
    }

    // 3. Translucent sculpted cortical shell with bright sulci/rim highlights
    renderFaceList(allBrain.filter((f) => f.nzNorm > 0), (rim) => Math.min(0.68, 0.30 + rim * 0.36), false);
  } else {
    // Solid anatomical sculpture with back-face culling
    const solidFaces = prepareFaces(brainMesh, false);
    renderFaceList(solidFaces, showLesion ? 0.84 : 1.0, false);
    if (showLesion) {
      const lesionFaces = prepareFaces(buildLesionMesh(), false);
      renderFaceList(lesionFaces, lesionAlpha * 0.9, true);
    }
  }

  // Orientation Axis Labels on full 3D Viewer
  if (!hero) {
    const isLight = document.documentElement.dataset.theme === 'light';
    const axes = [
      ['A', [0, 0, 1.15]],
      ['P', [0, 0, -1.15]],
      ['R', [0.95, 0, 0]],
      ['L', [-0.95, 0, 0]],
      ['S', [0, -0.82, 0]],
      ['I', [0, 0.95, 0]]
    ];
    ctx.font = '600 11px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const [lbl, pt] of axes) {
      const [rx, ry, rz] = rotate(pt);
      ctx.fillStyle = rz >= 0
        ? (isLight ? 'rgba(2, 132, 199, 0.95)' : 'rgba(81, 226, 239, 0.9)')
        : (isLight ? 'rgba(71, 85, 105, 0.55)' : 'rgba(160, 175, 197, 0.45)');
      ctx.fillText(lbl, centerX + rx * unit, centerY + ry * unit);
    }
    ctx.textAlign = 'start';
    ctx.textBaseline = 'alphabetic';
  }
}

function drawAllCanvases() {
  document.querySelectorAll('[data-scan]').forEach(drawScanCanvas);
  document.querySelectorAll('[data-model]').forEach(drawModelCanvas);
}

// ==========================================
// Pipeline Status Strip
// ==========================================
function paintPipeline() {
  const stepsEl = $('#steps');
  const statusEl = $('#pipe-status');
  const stepPages = ['upload', 'workspace', 'workspace', 'viewer', 'explain', 'reports'];
  if (stepsEl) {
    const rejected = state.activeResult && state.activeResult.is_valid_mri === false;
    stepsEl.innerHTML = stages
      .map((label, i) => {
        let cls = '';
        let prefix = '';
        if (rejected && i === 0) {
          cls = 'warn';
          prefix = '⚠ ';
        } else if (i < state.stage) {
          cls = 'done';
          prefix = '✓ ';
        } else if (i === state.stage && state.running) {
          cls = 'running';
          prefix = '◌ ';
        }
        return '<button type="button" class="step ' + cls + '" data-page="' + stepPages[i] + '" title="Open ' + label + ' view">' + prefix + label + '</button>';
      })
      .join('');
  }
  if (statusEl) {
    if (state.running) statusEl.textContent = 'Running stage ' + (state.stage + 1) + '/6…';
    else if (state.activeResult && state.activeResult.is_valid_mri === false) statusEl.textContent = 'Stopped at Stage 1 Gate';
    else statusEl.textContent = state.stage + '/6 completed';
  }
  document.querySelectorAll('[data-run]').forEach((b) => {
    b.disabled = state.running;
  });
}

// ==========================================
// Image Caching & Result Persistence
// ==========================================
function loadImageObj(src) {
  return new Promise((resolve) => {
    if (!src) {
      resolve(null);
      return;
    }
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

async function applyAnalysisResult(result) {
  state.activeResult = result;
  state.stage = result.is_valid_mri === false ? 1 : 6;
  state.running = false;

  const imgs = result.images || {};
  const [raw, gradcam, mask, overlay] = await Promise.all([
    loadImageObj(imgs.raw_scan),
    loadImageObj(imgs.gradcam_heatmap),
    loadImageObj(imgs.segmentation_mask),
    loadImageObj(imgs.segmentation_overlay)
  ]);
  state.loadedImages = { raw, gradcam, mask, overlay };

  if (result.analysis_id) {
    state.sessionCache.set(result.analysis_id, result);
    const s = getActiveSummary();
    const entry = {
      id: result.analysis_id,
      timestamp: Date.now(),
      filename: result.filename || 'scan.png',
      valid: result.is_valid_mri !== false,
      isTumor: s.isTumor,
      subtype: s.subtype,
      confidence: s.confidenceNum,
      volumeCm3: s.volumeCm3
    };
    state.history = [entry, ...state.history.filter((h) => h.id !== entry.id)].slice(0, 30);
  }

  render();
}

// ==========================================
// Backend API Calls (Authenticated & Account-Scoped)
// ==========================================
async function checkHealth() {
  const statusEl = $('#device-status');
  const dotEl = $('#side-status-dot');
  try {
    const res = await fetch('/health');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    const dev = String(data.device || 'CPU').toUpperCase();
    if (statusEl) statusEl.textContent = 'Online · ' + dev + ' PyTorch';
    if (dotEl) dotEl.classList.remove('offline');
  } catch {
    if (statusEl) statusEl.textContent = 'Offline / Check FastAPI';
    if (dotEl) dotEl.classList.add('offline');
  }
}

async function loadSamples() {
  try {
    const res = await apiFetch('/samples');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    if (data && Array.isArray(data.samples)) {
      state.samples = data.samples;
      if (state.samples.length && !state.samples.some((s) => s.id === state.activeSampleId)) {
        state.activeSampleId = state.samples[0].id;
      }
      if (state.page === 'upload') render();
    }
  } catch (err) {
    console.warn('[NeuroVision] Failed to fetch samples:', err);
  }
}

async function loadUserHistory() {
  try {
    const res = await apiFetch('/history');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    state.history = Array.isArray(data.history) ? data.history : [];
    render();
    // Returning users automatically see their own most recent scan; new users start fresh
    if (state.history.length > 0 && !state.activeResult) {
      await loadRunFromBackend(state.history[0].id, false);
    }
  } catch (err) {
    console.warn('[NeuroVision] Failed to load account history:', err);
  }
}

async function loadRunFromBackend(analysisId, navigateToWorkspace = true) {
  let result = state.sessionCache.get(analysisId);
  if (!result) {
    try {
      const res = await apiFetch('/history/' + encodeURIComponent(analysisId));
      if (!res.ok) throw new Error('HTTP ' + res.status);
      result = await res.json();
    } catch (err) {
      showToast('Could not load run: ' + err.message, 'error');
      return;
    }
  }
  await applyAnalysisResult(result);
  if (navigateToWorkspace) {
    location.hash = 'workspace';
    showToast('Loaded case #' + result.analysis_id, 'info');
  }
}

async function runSampleAnalysis(sampleId = state.activeSampleId, navigateToWorkspace = false) {
  if (state.running) return;
  state.activeSampleId = sampleId;
  state.running = true;
  state.stage = 1;
  paintPipeline();
  showLoader('Running PyTorch pipeline on sample ' + sampleId + '…');

  const ticker = setInterval(() => {
    if (state.stage < 5) {
      state.stage++;
      paintPipeline();
    }
  }, 240);

  const formData = new FormData();
  formData.append('sample_id', sampleId);
  formData.append('spacing_x', String(state.spacingX));
  formData.append('spacing_y', String(state.spacingY));
  formData.append('slice_thickness_z', String(state.sliceZ));
  formData.append('do_skull_strip', state.doSkullStrip ? 'true' : 'false');

  try {
    const res = await apiFetch('/analyze_sample', { method: 'POST', body: formData });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'HTTP ' + res.status);
    }
    const data = await res.json();
    clearInterval(ticker);
    await applyAnalysisResult(data);
    if (navigateToWorkspace) {
      location.hash = 'workspace';
    }
    showToast('Analyzed ' + (data.filename || sampleId) + ' for ' + (state.currentUser ? state.currentUser.username : 'account'), 'success');
  } catch (err) {
    clearInterval(ticker);
    state.running = false;
    paintPipeline();
    showToast('Analysis failed: ' + err.message, 'error');
  } finally {
    hideLoader();
  }
}

async function uploadAndAnalyze(file) {
  if (!file) return;
  const version = ++state.uploadVersion;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = '';

  if (file.size === 0 || file.size > 50 * 1024 * 1024) {
    state.localInspectNote = 'Please select a non-empty file up to 50 MB.';
    if (state.page === 'upload') render();
    return;
  }

  const name = (file.name || '').toLowerCase();
  const mime = (file.type || '').toLowerCase();
  if (/\.(nii(\.gz)?|dcm|dicom)$/.test(name)) {
    state.localInspectNote = file.name + ' · Volumetric/DICOM header detected. Upload 2D slice PNG/JPG for live single-slice PyTorch inference.';
    if (state.page === 'upload') render();
    showToast('Header inspected locally. Use PNG/JPG slice for live inference.', 'info');
    return;
  }

  const isSupportedExt = /\.(png|jpe?g|webp|bmp|tiff?)$/.test(name);
  const isSupportedMime = /^image\/(png|jpe?g|webp|bmp|tiff)$/.test(mime);
  if (!isSupportedExt && !isSupportedMime) {
    state.localInspectNote = 'Unsupported format. Please drop or select a PNG, JPG, WEBP or BMP cranial MRI slice.';
    if (state.page === 'upload') render();
    showToast(state.localInspectNote, 'warning');
    return;
  }

  state.previewUrl = URL.createObjectURL(file);
  state.localInspectNote = 'Running Stage 1 Quality Check and PyTorch multistage inference on ' + file.name + '…';
  if (state.page === 'upload') render();

  state.running = true;
  state.stage = 1;
  paintPipeline();
  showLoader('Evaluating ' + file.name + ' across Stage 1–5 models…');

  const formData = new FormData();
  formData.append('file', file);
  formData.append('spacing_x', String(state.spacingX));
  formData.append('spacing_y', String(state.spacingY));
  formData.append('slice_thickness_z', String(state.sliceZ));
  formData.append('do_skull_strip', state.doSkullStrip ? 'true' : 'false');
  formData.append('triage_threshold', (state.triageThreshold / 100).toFixed(2));

  try {
    const res = await apiFetch('/analyze', { method: 'POST', body: formData });
    if (version !== state.uploadVersion) return;
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'HTTP ' + res.status);
    }
    const data = await res.json();
    state.localInspectNote = data.is_valid_mri === false
      ? ('Rejected by Stage 1 Gate: ' + (data.quality_check_error || 'Non-MRI image'))
      : (file.name + ' · Inference complete (Session #' + data.analysis_id + ').');
    await applyAnalysisResult(data);
    location.hash = 'workspace';
    if (data.is_valid_mri === false) {
      showToast('Rejected by Stage 1 Quality Check: Non-MRI image', 'warning');
    } else {
      showToast('Scan ' + file.name + ' analyzed successfully', 'success');
    }
  } catch (err) {
    state.running = false;
    state.localInspectNote = 'Upload error: ' + err.message;
    paintPipeline();
    showToast('Inference failed: ' + err.message, 'error');
  } finally {
    hideLoader();
  }
}

// ==========================================
// Admin Console View & Actions (RBAC)
// ==========================================
function isAdminUser() {
  return Boolean(state.currentUser && state.currentUser.role === 'admin');
}

function renderAdminConsolePage() {
  if (!isAdminUser()) {
    return (
      title('Admin Console', 'Restricted system administration workspace.') +
      '<section class="card stack">' +
      '<h2>Administrator Access Required</h2>' +
      '<p>Your account (' + escapeHtml(state.currentUser ? state.currentUser.username : 'researcher') + ') holds the standard <strong>researcher</strong> role. Sign in with an administrator account to manage users, pipeline thresholds, and audit logs.</p>' +
      '<div class="actions"><button type="button" class="primary" data-page="dashboard">← Back to Dashboard</button></div>' +
      '</section>'
    );
  }

  const adm = state.admin;
  if (!adm.loadedOnce && !adm.loading) {
    setTimeout(() => loadAdminData(false), 0);
  }

  const tabs = [
    ['overview', 'Overview & Models'],
    ['users', 'Users & Roles (' + adm.users.length + ')'],
    ['scans', 'All Account Scans (' + adm.scans.length + ')'],
    ['settings', 'AI Pipeline Controls'],
    ['audit', 'Audit Log (' + adm.audit.length + ')']
  ];

  const ov = adm.overview || {};
  const uStats = ov.users || {};
  const sStats = ov.scans || {};
  const sys = adm.system || {};
  const st = adm.settings || {
    strict_brain_ood_gate: true,
    default_triage_threshold: 0.5,
    default_skull_strip: true,
    allow_public_registration: true
  };

  let bodyHtml = '';
  if (adm.error) {
    bodyHtml += '<div class="alert-warn" role="alert"><strong>Admin API Error:</strong> ' + escapeHtml(adm.error) + '</div>';
  }

  if (adm.tab === 'overview') {
    const models = Array.isArray(sys.models) ? sys.models : [];
    const subtypes = Array.isArray(ov.subtypes) ? ov.subtypes : [];
    const totalSub = subtypes.reduce((acc, x) => acc + Number(x.count || 0), 0) || 1;
    bodyHtml +=
      '<div class="metrics4">' +
      metric('Registered Users', String(uStats.total || 0), 'cyan', '☺', (uStats.active || 0) + ' active · ' + (uStats.active_sessions || 0) + ' sessions') +
      metric('Total MRI Scans', String(sStats.total || 0), 'violet', '⊞', (sStats.healthy || 0) + ' healthy · across all accounts') +
      metric('Tumors Detected', String(sStats.tumor_detected || 0), 'red', '⊙', 'Avg volume: ' + Number(sStats.avg_tumor_volume_cm3 || 0).toFixed(2) + ' cm³') +
      metric('Stage 1 Rejections', String(sStats.rejected_non_mri || 0), 'amber', '⚠', 'Avg conf: ' + Number(sStats.avg_confidence || 0).toFixed(1) + '%') +
      '</div>' +
      '<div class="grid2">' +
      '<section class="card">' +
      head('Model Checkpoints & Hardware', 'Device: ' + escapeHtml(sys.device || 'Checking…') + ' · PyTorch ' + escapeHtml(sys.torch_version || '--')) +
      '<div class="tablewrap" tabindex="0"><table>' +
      '<thead><tr><th>Module</th><th>File</th><th>Status</th><th>Size</th></tr></thead>' +
      '<tbody>' +
      (models.length
        ? models.map((m) => (
          '<tr>' +
          '<td><strong>' + escapeHtml(m.name) + '</strong></td>' +
          '<td class="mono">' + escapeHtml(m.filename) + '</td>' +
          '<td><span class="badge ' + (m.available ? 'ok' : 'off') + '">' + (m.available ? (m.loaded_in_memory ? 'Loaded' : 'Ready') : 'Missing') + '</span></td>' +
          '<td class="mono">' + Number(m.size_mb || 0).toFixed(2) + ' MB</td>' +
          '</tr>'
        )).join('')
        : '<tr><td colspan="4">Loading model telemetry…</td></tr>') +
      '</tbody>' +
      '</table></div>' +
      '</section>' +
      '<section class="card">' +
      head('Global Findings Breakdown', 'All scan classifications stored in SQLite') +
      (subtypes.length
        ? '<div class="stack">' + subtypes.map((item) => {
          const pct = ((Number(item.count || 0) / totalSub) * 100).toFixed(1);
          return (
            '<div class="prob-item">' +
            '<div class="prob-head"><span>' + escapeHtml(item.subtype) + '</span><span class="cyan">' + item.count + ' (' + pct + '%)</span></div>' +
            '<div class="bar"><b style="--pct:' + pct + '%"></b></div>' +
            '</div>'
          );
        }).join('') + '</div>'
        : '<p>No scans analyzed yet across accounts.</p>') +
      '</section>' +
      '</div>';
  } else if (adm.tab === 'users') {
    const q = (adm.userSearch || '').trim().toLowerCase();
    const filteredUsers = adm.users.filter((u) => !q || u.username.toLowerCase().includes(q) || u.email.toLowerCase().includes(q));
    bodyHtml +=
      '<section class="card stack" style="margin-block-end:14px">' +
      '<h2>Create Account</h2>' +
      '<form id="admin-create-user-form" class="admin-form-grid">' +
      '<div class="admin-field"><label for="adm-new-username">Username</label><input class="inline-input" id="adm-new-username" type="text" required minlength="2" placeholder="dr_sharma"></div>' +
      '<div class="admin-field"><label for="adm-new-email">Email</label><input class="inline-input" id="adm-new-email" type="email" required placeholder="sharma@hospital.org"></div>' +
      '<div class="admin-field"><label for="adm-new-password">Password</label><input class="inline-input" id="adm-new-password" type="password" required minlength="4" placeholder="Min 4 characters"></div>' +
      '<div class="admin-field"><label for="adm-new-role">Role</label><select class="inline-input" id="adm-new-role"><option value="researcher">Researcher</option><option value="admin">Administrator</option></select></div>' +
      '<div class="actions"><button type="submit" class="primary">Create User</button></div>' +
      '</form>' +
      '</section>' +
      '<section class="card">' +
      head('Registered Workstation Accounts', 'Manage roles, disable accounts, reset passwords, or remove inactive users.', '<input class="inline-input" style="max-inline-size:240px" id="adm-user-search" type="search" placeholder="Search username or email…" value="' + escapeHtml(adm.userSearch) + '">') +
      '<div class="tablewrap" tabindex="0"><table>' +
      '<thead><tr><th>User</th><th>Email</th><th>Role</th><th>Status</th><th>Scans</th><th>Sessions</th><th>Actions</th></tr></thead>' +
      '<tbody>' +
      (filteredUsers.length
        ? filteredUsers.map((u) => {
          const isSelf = state.currentUser && u.id === state.currentUser.id;
          const nextRole = u.role === 'admin' ? 'researcher' : 'admin';
          return (
            '<tr>' +
            '<td><strong>' + escapeHtml(u.username) + '</strong>' + (isSelf ? ' <span class="badge">You</span>' : '') + '</td>' +
            '<td>' + escapeHtml(u.email) + '</td>' +
            '<td><span class="badge ' + (u.role === 'admin' ? 'admin' : '') + '">' + escapeHtml(u.role) + '</span></td>' +
            '<td><span class="badge ' + (u.is_active ? 'ok' : 'off') + '">' + (u.is_active ? 'Active' : 'Disabled') + '</span></td>' +
            '<td class="mono">' + u.scan_count + '</td>' +
            '<td class="mono">' + u.active_sessions + '</td>' +
            '<td>' +
            '<div class="actions">' +
            '<button type="button" class="btn-sm" data-adm-role="' + u.id + '" data-next-role="' + nextRole + '"' + (isSelf ? ' disabled' : '') + '>' + (u.role === 'admin' ? 'Demote' : 'Make Admin') + '</button>' +
            '<button type="button" class="btn-sm" data-adm-toggle="' + u.id + '" data-next-active="' + (!u.is_active) + '"' + (isSelf ? ' disabled' : '') + '>' + (u.is_active ? 'Disable' : 'Enable') + '</button>' +
            '<button type="button" class="btn-sm" data-adm-pw-open="' + u.id + '">Reset PW</button>' +
            '<button type="button" class="btn-sm btn-danger" data-adm-del-user="' + u.id + '"' + (isSelf ? ' disabled' : '') + '>Delete</button>' +
            '</div>' +
            (adm.resetUserId === u.id
              ? '<div class="admin-pw-box">' +
              '<input class="inline-input" style="max-inline-size:170px" type="password" id="adm-pw-input-' + u.id + '" placeholder="New password (4+ chars)">' +
              '<button type="button" class="btn-sm primary" data-adm-pw-save="' + u.id + '">Save</button>' +
              '<button type="button" class="btn-sm" data-adm-pw-cancel>Cancel</button>' +
              '</div>'
              : '') +
            '</td>' +
            '</tr>'
          );
        }).join('')
        : '<tr><td colspan="7">No matching accounts found.</td></tr>') +
      '</tbody>' +
      '</table></div>' +
      '</section>';
  } else if (adm.tab === 'scans') {
    const filteredScans = adm.scans.filter((item) => {
      if (adm.scanFilter === 'tumor') return item.valid && item.isTumor;
      if (adm.scanFilter === 'healthy') return item.valid && !item.isTumor;
      if (adm.scanFilter === 'rejected') return !item.valid;
      return true;
    });
    bodyHtml +=
      '<section class="card">' +
      head(
        'Global MRI Scan Archive',
        'Audit predictions across all users or open any scan inside MRI Analysis.',
        '<div class="actions">' +
        '<select class="theme-select" id="adm-scan-filter" aria-label="Filter scans">' +
        '<option value="all"' + (adm.scanFilter === 'all' ? ' selected' : '') + '>All Scans</option>' +
        '<option value="tumor"' + (adm.scanFilter === 'tumor' ? ' selected' : '') + '>Tumor Detected</option>' +
        '<option value="healthy"' + (adm.scanFilter === 'healthy' ? ' selected' : '') + '>Healthy</option>' +
        '<option value="rejected"' + (adm.scanFilter === 'rejected' ? ' selected' : '') + '>Stage 1 Rejected</option>' +
        '</select>' +
        '<button type="button" class="btn-sm" id="adm-export-csv">Export CSV</button>' +
        '</div>'
      ) +
      '<div class="tablewrap" tabindex="0"><table>' +
      '<thead><tr><th>ID</th><th>Account</th><th>Scan File</th><th>Finding</th><th>Confidence</th><th>Volume</th><th>Actions</th></tr></thead>' +
      '<tbody>' +
      (filteredScans.length
        ? filteredScans.map((item) => (
          '<tr>' +
          '<td class="mono">#' + escapeHtml(item.id) + '</td>' +
          '<td><strong>' + escapeHtml(item.owner) + '</strong></td>' +
          '<td>' + escapeHtml(item.filename) + '<small style="display:block;color:var(--muted)">' + escapeHtml(new Date(item.timestamp).toLocaleString()) + '</small></td>' +
          '<td><span class="' + (item.valid === false ? 'amber' : item.isTumor ? 'red' : 'green') + '">' + escapeHtml(item.subtype) + '</span></td>' +
          '<td class="mono">' + (item.valid === false ? 'N/A' : Number(item.confidence).toFixed(1) + '%') + '</td>' +
          '<td class="mono">' + Number(item.volumeCm3).toFixed(3) + ' cm³</td>' +
          '<td><div class="actions">' +
          '<button type="button" class="btn-sm primary" data-adm-inspect="' + escapeHtml(item.id) + '">Inspect</button>' +
          '<button type="button" class="btn-sm btn-danger" data-adm-del-scan="' + escapeHtml(item.id) + '">Delete</button>' +
          '</div></td>' +
          '</tr>'
        )).join('')
        : '<tr><td colspan="7">No scans match the selected filter.</td></tr>') +
      '</tbody>' +
      '</table></div>' +
      '</section>';
  } else if (adm.tab === 'settings') {
    bodyHtml +=
      '<section class="card stack">' +
      '<h2>AI Pipeline &amp; Access Controls</h2>' +
      '<p>Configure server-side Stage 1 validation strictness, workstation defaults, and public self-registration.</p>' +
      '<label class="checkbox-inline"><input type="checkbox" id="adm-set-ood"' + (st.strict_brain_ood_gate ? ' checked' : '') + '> Strict Brain-Only OOD Validation Gate (rejects non-brain scans &amp; photos)</label>' +
      '<label class="checkbox-inline"><input type="checkbox" id="adm-set-skull"' + (st.default_skull_strip ? ' checked' : '') + '> Enable Otsu Skull-Stripping by default</label>' +
      '<label class="checkbox-inline"><input type="checkbox" id="adm-set-reg"' + (st.allow_public_registration ? ' checked' : '') + '> Allow public self-registration on /login</label>' +
      '<div class="controlbar">' +
      '<label>Default Triage Threshold <input id="adm-set-thresh" type="range" min="10" max="95" step="5" value="' + Math.round(Number(st.default_triage_threshold || 0.5) * 100) + '"> <output id="adm-set-thresh-out">' + Math.round(Number(st.default_triage_threshold || 0.5) * 100) + '%</output></label>' +
      '</div>' +
      '<div class="actions"><button type="button" class="primary" id="adm-save-settings">Save System Settings</button></div>' +
      '</section>';
  } else if (adm.tab === 'audit') {
    bodyHtml +=
      '<section class="card">' +
      head('Security &amp; Administrative Audit Log', 'Recent sign-ins, registrations, user updates, settings changes, and deletions.') +
      '<div class="tablewrap" tabindex="0"><table>' +
      '<thead><tr><th>Timestamp</th><th>Actor</th><th>Action</th><th>Target</th><th>Details</th></tr></thead>' +
      '<tbody>' +
      (adm.audit.length
        ? adm.audit.map((ev) => (
          '<tr>' +
          '<td class="mono">' + escapeHtml(new Date(ev.created_at).toLocaleString()) + '</td>' +
          '<td><strong>' + escapeHtml(ev.actor) + '</strong></td>' +
          '<td><span class="badge">' + escapeHtml(ev.action) + '</span></td>' +
          '<td>' + escapeHtml(ev.target) + '</td>' +
          '<td>' + escapeHtml(ev.detail) + '</td>' +
          '</tr>'
        )).join('')
        : '<tr><td colspan="5">No audit events recorded yet.</td></tr>') +
      '</tbody>' +
      '</table></div>' +
      '</section>';
  }

  return (
    title('Admin Console', 'User access control, global MRI scan supervision, AI pipeline settings, and audit trail.') +
    '<div class="admin-tabs">' +
    tabs.map(([id, label]) => (
      '<button type="button" data-adm-tab="' + id + '" class="' + (adm.tab === id ? 'primary' : '') + '">' + escapeHtml(label) + '</button>'
    )).join('') +
    '<button type="button" id="adm-refresh">' + (adm.loading ? 'Refreshing…' : '↻ Refresh') + '</button>' +
    '</div>' +
    bodyHtml
  );
}

async function loadAdminData(showSuccessToast = false) {
  if (!isAdminUser()) return;
  state.admin.loading = true;
  state.admin.error = '';
  try {
    const [ovRes, uRes, sRes] = await Promise.all([
      apiFetch('/admin/overview'),
      apiFetch('/admin/users'),
      apiFetch('/admin/scans')
    ]);
    if (!ovRes.ok || !uRes.ok || !sRes.ok) {
      throw new Error('HTTP ' + (ovRes.ok ? (uRes.ok ? sRes.status : uRes.status) : ovRes.status));
    }
    const [ovData, uData, sData] = await Promise.all([ovRes.json(), uRes.json(), sRes.json()]);
    state.admin.overview = ovData.overview;
    state.admin.system = ovData.system;
    state.admin.settings = ovData.settings;
    state.admin.audit = ovData.audit_logs || [];
    state.admin.users = uData.users || [];
    state.admin.scans = sData.scans || [];
    state.admin.loadedOnce = true;
    if (showSuccessToast) showToast('Admin telemetry refreshed', 'info');
  } catch (err) {
    state.admin.error = err.message;
  } finally {
    state.admin.loading = false;
    if (state.page === 'admin') render();
  }
}

async function adminInspectScan(analysisId) {
  try {
    const res = await apiFetch('/admin/scans/' + encodeURIComponent(analysisId));
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const result = await res.json();
    await applyAnalysisResult(result);
    location.hash = 'workspace';
    showToast('Inspecting case #' + result.analysis_id + ' (' + (result.owner || 'user') + ')', 'info');
  } catch (err) {
    showToast('Could not inspect scan: ' + err.message, 'error');
  }
}

function exportAdminScansCsv() {
  const rows = [['analysis_id', 'owner', 'filename', 'valid_mri', 'tumor_detected', 'subtype', 'confidence_percent', 'volume_cm3', 'timestamp']];
  for (const s of state.admin.scans) {
    rows.push([s.id, s.owner, s.filename, s.valid, s.isTumor, s.subtype, s.confidence, s.volumeCm3, new Date(s.timestamp).toISOString()]);
  }
  const csv = rows.map((r) => r.map((v) => '"' + String(v ?? '').replace(/"/g, '""') + '"').join(',')).join('\n');
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = 'neurovision-admin-scans.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  showToast('Exported global scans CSV', 'success');
}

// ==========================================
// Progression & Dynamic PDF Export
// ==========================================
function updateCompareBars() {
  const v0El = $('#volume0');
  const v1El = $('#volume1');
  if (!v0El || !v1El) return;
  const v0 = Number(v0El.value);
  const v1 = Number(v1El.value);
  $('#read0').textContent = v0.toFixed(1) + ' cm³';
  $('#read1').textContent = v1.toFixed(1) + ' cm³';
  $('#bar0').style.setProperty('--pct', ((v0 / 40) * 100).toFixed(1) + '%');
  $('#bar1').style.setProperty('--pct', ((v1 / 40) * 100).toFixed(1) + '%');
  const delta = v1 - v0;
  const sign = (n) => (n > 0 ? '+' : '') + n.toFixed(1);
  $('#difference').textContent = sign(delta) + ' cm³';
  $('#percent').textContent = v0 > 0 ? sign((delta / v0) * 100) + '%' : 'N/A (0 baseline)';
}

function downloadPdfReport() {
  const r = state.activeResult;
  const s = getActiveSummary();
  const safeAscii = (txt) => String(txt || '').replace(/[^\x20-\x7E]/g, ' ').replace(/[()\\]/g, '');
  const lines = [
    'NeuroVision AI | Multistage Brain MRI Research Report',
    'Case: ' + (r ? r.filename + ' (Session #' + r.analysis_id + ')' : 'N/A'),
    'Stage 1 MRI Gate: ' + (r && r.is_valid_mri === false ? 'REJECTED' : 'PASSED'),
    'Diagnostic Finding: ' + s.verdict,
    'Multi-Class Subtype: ' + s.subtype,
    'ResNet-18 Triage Confidence: ' + s.confidenceStr,
    'Segmented Tumor Volume: ' + s.volumeStr + ' (' + s.pixels + ' px)',
    'Surface Area & Caliper: ' + s.areaCm2.toFixed(2) + ' cm2 | Max ' + s.diameterMm.toFixed(1) + ' mm',
    'Voxel Spacing (dx, dy, dz): ' + state.spacingX + ' x ' + state.spacingY + ' x ' + state.sliceZ + ' mm',
    'Department of AIML, BGMIT Mudhol (VTU Belagavi)'
  ].map(safeAscii);

  const stream = 'BT /F1 13 Tf 48 740 Td ' + lines.map((line, i) => (i ? '0 -26 Td ' : '') + '(' + line + ') Tj').join('\n') + ' ET';
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
    '<< /Length ' + stream.length + ' >>\nstream\n' + stream + '\nendstream'
  ];

  let body = '%PDF-1.4\n';
  const offsets = objects.map((obj, i) => {
    const off = body.length;
    body += (i + 1) + ' 0 obj\n' + obj + '\nendobj\n';
    return off;
  });
  const xref = body.length;
  body += 'xref\n0 6\n0000000000 65535 f \n' +
    offsets.map((n) => String(n).padStart(10, '0') + ' 00000 n \n').join('') +
    'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n' + xref + '\n%%EOF';

  const url = URL.createObjectURL(new Blob([body], { type: 'application/pdf' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = 'neurovision-' + (r ? r.analysis_id : 'report') + '.pdf';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  showToast('PDF report generated', 'success');
}

// ==========================================
// Event Binding per Rendered Page
// ==========================================
function bindPageHandlers() {
  document.querySelectorAll('[data-control]').forEach((input) => {
    input.oninput = () => {
      const val = Number(input.value);
      switch (input.dataset.control) {
        case 'zoom':
          state.zoom = val;
          if ($('#zoom-out')) $('#zoom-out').textContent = val.toFixed(2) + '×';
          break;
        case 'opacity':
          state.opacity = val;
          if ($('#opacity-out')) $('#opacity-out').textContent = Math.round(val * 100) + '%';
          break;
        case 'split':
          state.split = val;
          break;
        case 'scale':
          state.scale = val;
          if ($('#scale-out')) $('#scale-out').textContent = val.toFixed(2) + '×';
          break;
      }
      drawAllCanvases();
    };
  });

  const invertBtn = $('#btn-invert-contrast');
  if (invertBtn) {
    invertBtn.onclick = () => {
      const active = document.body.classList.toggle('invert-mode');
      invertBtn.textContent = active ? 'Standard Contrast' : 'Invert Contrast';
    };
  }

  // Clickable image lightbox for MRI scan cards
  document.querySelectorAll('.scan-canvas-wrap').forEach((wrap) => {
    const type = wrap.dataset.zoomType;
    if (!type || type === 'lens') return;
    wrap.onclick = () => {
      const imgs = (state.activeResult && state.activeResult.images) || {};
      const src = type === 'raw' ? imgs.raw_scan : type === 'mask' ? imgs.segmentation_overlay : imgs.gradcam_heatmap;
      const modal = $('#lightbox-modal');
      if (!src) {
        showToast('Upload an MRI scan or run a benchmark first to view full-resolution slices.', 'info');
        return;
      }
      if (!modal) return;
      $('#lightbox-img').src = src;
      $('#lightbox-title').textContent = type === 'raw' ? 'Original MRI Scan' : type === 'mask' ? 'U-Net Segmentation Overlay' : 'Grad-CAM Saliency Map';
      modal.showModal();
    };
  });

  if (state.page === 'upload') {
    document.querySelectorAll('.sample-card[data-sample]').forEach((card) => {
      card.ondblclick = () => runSampleAnalysis(card.dataset.sample, true);
    });
    const fileInput = $('#file');
    const drop = $('#drop');
    if (fileInput) {
      fileInput.onchange = (e) => {
        const picked = e.target.files && e.target.files[0];
        if (picked) uploadAndAnalyze(picked);
        fileInput.value = '';
      };
    }
    if (drop) {
      let dragDepth = 0;
      drop.onclick = (e) => {
        if (!fileInput || e.target.closest('label.button') || e.target === fileInput) return;
        fileInput.click();
      };
      drop.ondragenter = (e) => {
        e.preventDefault();
        e.stopPropagation();
        dragDepth += 1;
        if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
        drop.classList.add('over');
      };
      drop.ondragover = (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
        drop.classList.add('over');
      };
      drop.ondragleave = (e) => {
        e.preventDefault();
        e.stopPropagation();
        dragDepth = Math.max(0, dragDepth - 1);
        if (dragDepth === 0 && !drop.contains(e.relatedTarget)) {
          drop.classList.remove('over');
        }
      };
      drop.ondrop = (e) => {
        e.preventDefault();
        e.stopPropagation();
        dragDepth = 0;
        globalDragDepth = 0;
        document.body.classList.remove('global-drop-active');
        drop.classList.remove('over');
        handleDroppedDataTransfer(e.dataTransfer);
      };
    }

    const sx = $('#spacing-x');
    const sy = $('#spacing-y');
    const sz = $('#slice-z');
    const chk = $('#chk-skull-strip');
    const th = $('#triage-thresh');
    if (sx) sx.oninput = () => { state.spacingX = Number(sx.value) || 1.0; };
    if (sy) sy.oninput = () => { state.spacingY = Number(sy.value) || 1.0; };
    if (sz) sz.oninput = () => { state.sliceZ = Number(sz.value) || 3.0; };
    if (chk) chk.onchange = () => { state.doSkullStrip = chk.checked; };
    if (th) {
      th.oninput = () => {
        state.triageThreshold = Number(th.value);
        if ($('#thresh-read')) $('#thresh-read').textContent = state.triageThreshold + '%';
      };
    }
  }

  if (state.page === 'viewer') {
    const model = $('.viewer3d');
    if (model) {
      let prev = null;
      model.onpointerdown = (e) => {
        state.autoRotate = false;
        state.viewerPreset = null;
        document.querySelectorAll('[data-view3d]').forEach((b) => b.classList.remove('primary'));
        const spinBtn = $('#toggle-spin');
        if (spinBtn) spinBtn.textContent = 'Auto-Rotate';
        model.setPointerCapture(e.pointerId);
        prev = [e.clientX, e.clientY];
      };
      model.onpointermove = (e) => {
        if (!prev) return;
        state.yaw += (e.clientX - prev[0]) * 0.012;
        state.pitch = Math.max(-1.55, Math.min(1.55, state.pitch - (e.clientY - prev[1]) * 0.012));
        prev = [e.clientX, e.clientY];
        drawModelCanvas(model);
      };
      model.onlostpointercapture = () => { prev = null; };
      model.onkeydown = (e) => {
        const dirs = { ArrowLeft: [-0.15, 0], ArrowRight: [0.15, 0], ArrowUp: [0, -0.15], ArrowDown: [0, 0.15] };
        const d = dirs[e.key];
        if (!d) return;
        e.preventDefault();
        state.yaw += d[0];
        state.pitch = Math.max(-1.55, Math.min(1.55, state.pitch + d[1]));
        drawModelCanvas(model);
      };
    }

    const presets3d = {
      oblique: [0.72, -0.24],
      axial: [Math.PI, -1.48],
      sagittal: [-Math.PI / 2, -0.05],
      coronal: [0, -0.05]
    };
    document.querySelectorAll('[data-view3d]').forEach((btn) => {
      btn.onclick = () => {
        const p = presets3d[btn.dataset.view3d];
        if (!p || !model) return;
        state.autoRotate = false;
        state.viewerPreset = btn.dataset.view3d;
        document.querySelectorAll('[data-view3d]').forEach((b) => b.classList.toggle('primary', b === btn));
        const spinBtn = $('#toggle-spin');
        if (spinBtn) spinBtn.textContent = 'Auto-Rotate';
        state.yaw = p[0];
        state.pitch = p[1];
        drawModelCanvas(model);
      };
    });

    const glassBtn = $('#toggle-glass');
    if (glassBtn) {
      glassBtn.onclick = () => {
        state.glassBrain = !state.glassBrain;
        glassBtn.classList.toggle('primary', state.glassBrain);
        glassBtn.textContent = state.glassBrain ? 'Cortex: Glass X-Ray' : 'Cortex: Solid Anatomy';
        if (model) drawModelCanvas(model);
      };
    }

    const spinBtn = $('#toggle-spin');
    if (spinBtn) {
      spinBtn.onclick = () => {
        state.autoRotate = !state.autoRotate;
        spinBtn.textContent = state.autoRotate ? 'Pause Spin' : 'Auto-Rotate';
        if (state.autoRotate) tickAutoRotate();
      };
    }

    const resetBtn = $('#reset3d');
    if (resetBtn) {
      resetBtn.onclick = () => {
        state.yaw = 0.72;
        state.pitch = -0.24;
        state.scale = 1;
        state.opacity = 0.78;
        state.glassBrain = true;
        state.autoRotate = false;
        state.viewerPreset = 'oblique';
        render();
        const rEl = $('#reset3d');
        if (rEl) rEl.focus();
      };
    }
  }

  if (state.page === 'history') {
    document.querySelectorAll('[id^="volume"]').forEach((el) => {
      el.oninput = updateCompareBars;
    });
    updateCompareBars();
    const clearBtn = $('#clear-history');
    if (clearBtn) {
      clearBtn.onclick = async () => {
        try {
          const res = await apiFetch('/history', { method: 'DELETE' });
          if (!res.ok) throw new Error('HTTP ' + res.status);
          state.history = [];
          state.sessionCache.clear();
          state.activeResult = null;
          state.loadedImages = { raw: null, gradcam: null, mask: null, overlay: null };
          state.stage = 0;
          render();
          showToast('Account history cleared', 'info');
        } catch (err) {
          showToast('Failed to clear history: ' + err.message, 'error');
        }
      };
    }
  }

  if (state.page === 'reports') {
    if ($('#pdf')) {
      $('#pdf').onclick = () => {
        if (!state.activeResult) {
          showToast('Run an MRI scan or benchmark first before exporting a PDF.', 'warning');
          return;
        }
        downloadPdfReport();
      };
    }
    if ($('#btn-print-report')) {
      $('#btn-print-report').onclick = () => {
        if (!state.activeResult) {
          showToast('Run an MRI scan or benchmark first before printing.', 'warning');
          return;
        }
        window.print();
      };
    }
    if ($('#btn-copy-json')) {
      $('#btn-copy-json').onclick = async () => {
        if (!state.activeResult) {
          showToast('No analysis result loaded yet.', 'warning');
          return;
        }
        try {
          await navigator.clipboard.writeText(JSON.stringify(state.activeResult, null, 2));
          showToast('Clinical JSON copied to clipboard', 'success');
        } catch {
          showToast('Clipboard permission denied', 'error');
        }
      };
    }
  }
  if (state.page === 'admin' && isAdminUser()) {
    const refreshBtn = $('#adm-refresh');
    if (refreshBtn) refreshBtn.onclick = () => loadAdminData(true);

    const searchInput = $('#adm-user-search');
    if (searchInput) {
      searchInput.oninput = () => {
        state.admin.userSearch = searchInput.value;
        const caret = searchInput.selectionStart;
        render();
        const el = $('#adm-user-search');
        if (el) {
          el.focus();
          if (caret != null) el.setSelectionRange(caret, caret);
        }
      };
    }

    const createForm = $('#admin-create-user-form');
    if (createForm) {
      createForm.onsubmit = async (e) => {
        e.preventDefault();
        const username = $('#adm-new-username').value.trim();
        const email = $('#adm-new-email').value.trim();
        const password = $('#adm-new-password').value;
        const role = $('#adm-new-role').value;
        try {
          const res = await apiFetch('/admin/users', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, email, password, role })
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
          showToast('Created account "' + data.user.username + '" (' + data.user.role + ')', 'success');
          await loadAdminData(false);
        } catch (err) {
          showToast(err.message, 'error');
        }
      };
    }

    const scanFilter = $('#adm-scan-filter');
    if (scanFilter) {
      scanFilter.onchange = () => {
        state.admin.scanFilter = scanFilter.value;
        render();
      };
    }

    const exportBtn = $('#adm-export-csv');
    if (exportBtn) exportBtn.onclick = exportAdminScansCsv;

    const threshSlider = $('#adm-set-thresh');
    if (threshSlider) {
      threshSlider.oninput = () => {
        if ($('#adm-set-thresh-out')) $('#adm-set-thresh-out').textContent = threshSlider.value + '%';
      };
    }

    const saveSettingsBtn = $('#adm-save-settings');
    if (saveSettingsBtn) {
      saveSettingsBtn.onclick = async () => {
        const body = {
          strict_brain_ood_gate: Boolean($('#adm-set-ood') && $('#adm-set-ood').checked),
          default_skull_strip: Boolean($('#adm-set-skull') && $('#adm-set-skull').checked),
          allow_public_registration: Boolean($('#adm-set-reg') && $('#adm-set-reg').checked),
          default_triage_threshold: Number(threshSlider ? threshSlider.value : 50) / 100
        };
        try {
          const res = await apiFetch('/admin/settings', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
          state.admin.settings = data.settings;
          state.doSkullStrip = data.settings.default_skull_strip;
          state.triageThreshold = Math.round(Number(data.settings.default_triage_threshold) * 100);
          showToast('System settings saved', 'success');
          await loadAdminData(false);
        } catch (err) {
          showToast(err.message, 'error');
        }
      };
    }
  }
}

document.addEventListener('click', (e) => {
  const btn = e.target.closest('button');
  if (!btn) return;
  if (btn.dataset.page) {
    location.hash = btn.dataset.page;
    return;
  }
  if (btn.dataset.sample) {
    state.activeSampleId = btn.dataset.sample;
    const picked = state.samples.find((item) => item.id === state.activeSampleId);
    document.querySelectorAll('.sample-card[data-sample]').forEach((card) => {
      const isSelected = card.dataset.sample === state.activeSampleId;
      card.classList.toggle('active', isSelected);
      card.setAttribute('aria-pressed', isSelected ? 'true' : 'false');
    });
    const runBtn = $('#btn-run-selected');
    if (runBtn && picked) {
      runBtn.textContent = 'Analyze "' + (picked.category || picked.name) + '" Sample';
    }
    return;
  }
  if (btn.hasAttribute('data-run')) {
    const shouldGoWorkspace = !['workspace', 'viewer', 'explain'].includes(state.page);
    runSampleAnalysis(state.activeSampleId, shouldGoWorkspace);
    return;
  }
  if (btn.dataset.topic != null) {
    const idx = Number(btn.dataset.topic);
    state.activeTopic = idx;
    document.querySelectorAll('#topics [data-topic]').forEach((tBtn) => {
      const isCur = Number(tBtn.dataset.topic) === idx;
      tBtn.classList.toggle('primary', isCur);
      tBtn.setAttribute('aria-pressed', isCur ? 'true' : 'false');
    });
    const out = $('#answer');
    if (out) out.textContent = Object.values(answers)[idx] || '';
    return;
  }
  if (btn.dataset.loadRun) {
    loadRunFromBackend(btn.dataset.loadRun, true);
    return;
  }
  if (btn.dataset.admTab) {
    state.admin.tab = btn.dataset.admTab;
    render();
    return;
  }
  if (btn.dataset.admInspect) {
    adminInspectScan(btn.dataset.admInspect);
    return;
  }
  if (btn.dataset.admDelScan) {
    const delId = btn.dataset.admDelScan;
    apiFetch('/admin/scans/' + encodeURIComponent(delId), { method: 'DELETE' })
      .then(async (res) => {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        state.history = state.history.filter((h) => h.id !== delId);
        state.sessionCache.delete(delId);
        if (state.activeResult && state.activeResult.analysis_id === delId) {
          state.activeResult = null;
          state.loadedImages = { raw: null, gradcam: null, mask: null, overlay: null };
          state.stage = 0;
        }
        showToast('Scan #' + delId + ' deleted', 'info');
        await loadAdminData(false);
      })
      .catch((err) => showToast('Delete failed: ' + err.message, 'error'));
    return;
  }
  if (btn.dataset.admRole) {
    apiFetch('/admin/users/' + encodeURIComponent(btn.dataset.admRole), {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ role: btn.dataset.nextRole })
    })
      .then(async (res) => {
        const d = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(d.detail || 'HTTP ' + res.status);
        showToast('Updated role to ' + d.user.role, 'success');
        await loadAdminData(false);
      })
      .catch((err) => showToast(err.message, 'error'));
    return;
  }
  if (btn.dataset.admToggle) {
    const nextActive = btn.dataset.nextActive === 'true';
    apiFetch('/admin/users/' + encodeURIComponent(btn.dataset.admToggle), {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ is_active: nextActive })
    })
      .then(async (res) => {
        const d = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(d.detail || 'HTTP ' + res.status);
        showToast((nextActive ? 'Enabled ' : 'Disabled ') + d.user.username, 'info');
        await loadAdminData(false);
      })
      .catch((err) => showToast(err.message, 'error'));
    return;
  }
  if (btn.dataset.admPwOpen) {
    state.admin.resetUserId = Number(btn.dataset.admPwOpen);
    render();
    return;
  }
  if (btn.hasAttribute('data-adm-pw-cancel')) {
    state.admin.resetUserId = null;
    render();
    return;
  }
  if (btn.dataset.admPwSave) {
    const uid = Number(btn.dataset.admPwSave);
    const inp = $('#adm-pw-input-' + uid);
    const newPassword = inp ? inp.value : '';
    if (!newPassword || newPassword.length < 4) {
      showToast('Password must be at least 4 characters.', 'warning');
      return;
    }
    apiFetch('/admin/users/' + encodeURIComponent(uid), {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ new_password: newPassword })
    })
      .then(async (res) => {
        const d = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(d.detail || 'HTTP ' + res.status);
        state.admin.resetUserId = null;
        showToast('Password reset for ' + d.user.username, 'success');
        await loadAdminData(false);
      })
      .catch((err) => showToast(err.message, 'error'));
    return;
  }
  if (btn.dataset.admDelUser) {
    apiFetch('/admin/users/' + encodeURIComponent(btn.dataset.admDelUser), { method: 'DELETE' })
      .then(async (res) => {
        const d = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(d.detail || 'HTTP ' + res.status);
        showToast('User account deleted', 'info');
        await loadAdminData(false);
      })
      .catch((err) => showToast(err.message, 'error'));
  }
});

const lightboxModalEl = $('#lightbox-modal');
if (lightboxModalEl) {
  lightboxModalEl.addEventListener('click', (e) => {
    if (e.target === lightboxModalEl) lightboxModalEl.close();
  });
}

function tickAutoRotate() {
  if (!state.autoRotate || state.page !== 'viewer') return;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    state.autoRotate = false;
    return;
  }
  const model = $('.viewer3d');
  if (!model) return;
  state.yaw += 0.014;
  drawModelCanvas(model);
  requestAnimationFrame(tickAutoRotate);
}

window.addEventListener('hashchange', () => {
  state.autoRotate = false;
  render();
  window.scrollTo(0, 0);
});
window.addEventListener('resize', drawAllCanvases);

// Synced Multi-Theme Switcher (Hospital Light default, Clinical Slate, Surgical Sage, Obsidian Violet)
const THEME_KEY = 'neurovision-theme-v3';
function initThemeSwitcher() {
  const themeSelect = $('#theme-select');
  if (!themeSelect) return;
  const active = document.documentElement.dataset.theme || 'light';
  themeSelect.value = active;
  themeSelect.addEventListener('change', () => {
    const next = themeSelect.value;
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem(THEME_KEY, next); } catch { }
    drawAllCanvases();
  });
}

// Global drag-and-drop protection + workstation-wide MRI drop support
let globalDragDepth = 0;

function dataUrlToFile(dataUrl) {
  const match = /^data:(image\/[a-z0-9.+-]+);base64,(.+)$/i.exec(dataUrl || '');
  if (!match) return null;
  const mime = match[1].toLowerCase();
  const ext = mime.includes('jpeg') ? 'jpg' : (mime.split('/')[1] || 'png').replace(/[^a-z0-9]/g, '');
  const bin = atob(match[2]);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
  return new File([bytes], 'dropped_scan.' + ext, { type: mime });
}

function extractDroppedFile(dt) {
  if (!dt) return null;
  if (dt.files && dt.files.length > 0) {
    for (const f of dt.files) {
      if (f && f.size > 0) return f;
    }
    return dt.files[0];
  }
  if (dt.items && dt.items.length > 0) {
    for (const item of dt.items) {
      if (item.kind === 'file') {
        const f = item.getAsFile();
        if (f) return f;
      }
    }
  }
  return null;
}

async function analyzeImageUrl(imageUrl) {
  if (!imageUrl) return;
  const version = ++state.uploadVersion;
  if (state.previewUrl && state.previewUrl.startsWith('blob:')) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = imageUrl;
  state.localInspectNote = 'Fetching dragged web image and running Stage 1–5 analysis…';
  if (state.page === 'upload') render();

  state.running = true;
  state.stage = 1;
  paintPipeline();
  showLoader('Fetching dragged image & running Stage 1–5 MRI pipeline…');

  try {
    const res = await apiFetch('/analyze_url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_url: imageUrl,
        spacing_x: state.spacingX,
        spacing_y: state.spacingY,
        slice_thickness_z: state.sliceZ,
        do_skull_strip: state.doSkullStrip,
        triage_threshold: Number((state.triageThreshold / 100).toFixed(2))
      })
    });
    if (version !== state.uploadVersion) return;
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'HTTP ' + res.status);
    }
    const data = await res.json();
    state.localInspectNote = data.is_valid_mri === false
      ? ('Rejected by Stage 1 Gate: ' + (data.quality_check_error || 'Non-MRI image'))
      : ((data.filename || 'web_scan') + ' · Inference complete (Session #' + data.analysis_id + ').');
    await applyAnalysisResult(data);
    location.hash = 'workspace';
    if (data.is_valid_mri === false) {
      showToast('Rejected by Stage 1 Quality Check: Non-MRI image', 'warning');
    } else {
      showToast('Dragged web MRI analyzed successfully', 'success');
    }
  } catch (err) {
    state.running = false;
    state.localInspectNote = 'Web drop error: ' + err.message;
    paintPipeline();
    if (state.page === 'upload') render();
    showToast(err.message || 'Could not analyze dragged image URL', 'warning');
  } finally {
    hideLoader();
  }
}

function extractDraggedImageUrl(dt) {
  if (!dt) return '';
  const html = dt.getData('text/html') || '';
  if (html) {
    try {
      const doc = new DOMParser().parseFromString(html, 'text/html');
      const img = doc.querySelector('img[src]');
      if (img) {
        const src = (img.getAttribute('src') || '').trim();
        if (src) return src;
      }
    } catch { }
  }

  const rawUri = (dt.getData('text/uri-list') || dt.getData('text/plain') || '')
    .split(/\r?\n/)
    .map((line) => line.trim())
    .find((line) => line && !line.startsWith('#')) || '';

  if (rawUri) {
    try {
      const parsed = new URL(rawUri);
      const imgParam = parsed.searchParams.get('imgurl') || parsed.searchParams.get('mediaurl');
      if (imgParam && /^https?:\/\//i.test(imgParam)) return imgParam;
    } catch { }
    return rawUri;
  }
  return '';
}

function handleDroppedDataTransfer(dt) {
  const file = extractDroppedFile(dt);
  if (file) {
    uploadAndAnalyze(file);
    return;
  }
  const uri = extractDraggedImageUrl(dt);
  if (uri.startsWith('data:image/')) {
    const converted = dataUrlToFile(uri);
    if (converted) {
      uploadAndAnalyze(converted);
      return;
    }
  }
  if (/^https?:\/\//i.test(uri)) {
    analyzeImageUrl(uri);
    return;
  }
  showToast('No image file or web image detected in drop. Please drop a PNG/JPG MRI scan.', 'warning');
}

function hasDraggedPayload(dt) {
  if (!dt) return false;
  if (dt.files && dt.files.length > 0) return true;
  if (dt.types) {
    const types = Array.from(dt.types);
    return (
      types.includes('Files') ||
      types.includes('public.file-url') ||
      types.includes('text/uri-list') ||
      types.includes('text/x-moz-url')
    );
  }
  return false;
}

window.addEventListener('dragenter', (e) => {
  if (!hasDraggedPayload(e.dataTransfer)) return;
  e.preventDefault();
  globalDragDepth += 1;
  document.body.classList.add('global-drop-active');
});

window.addEventListener('dragover', (e) => {
  if (!hasDraggedPayload(e.dataTransfer)) return;
  e.preventDefault();
  if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
});

window.addEventListener('dragleave', (e) => {
  if (globalDragDepth === 0) return;
  globalDragDepth = Math.max(0, globalDragDepth - 1);
  if (globalDragDepth === 0 || (e.clientX <= 0 && e.clientY <= 0)) {
    globalDragDepth = 0;
    document.body.classList.remove('global-drop-active');
  }
});

window.addEventListener('drop', (e) => {
  e.preventDefault();
  globalDragDepth = 0;
  document.body.classList.remove('global-drop-active');
  if (hasDraggedPayload(e.dataTransfer) || (e.dataTransfer && (e.dataTransfer.files.length || e.dataTransfer.items.length))) {
    handleDroppedDataTransfer(e.dataTransfer);
  }
});

// Server-Verified Auth Session & Account-Isolated Boot
async function bootWorkstation() {
  initThemeSwitcher();
  const logoutBtn = $('#btn-logout');
  if (logoutBtn) {
    logoutBtn.addEventListener('click', async () => {
      try {
        await fetch('/auth/logout', { method: 'POST', credentials: 'same-origin' });
      } catch { }
      try { localStorage.removeItem('neurovision-auth-session'); } catch { }
      window.location.replace('/login');
    });
  }

  try {
    const authRes = await apiFetch('/auth/me');
    if (!authRes.ok) {
      window.location.replace('/login');
      return;
    }
    const authData = await authRes.json();
    state.currentUser = authData.user;
    if (authData.defaults) {
      if (authData.defaults.triage_threshold != null) {
        state.triageThreshold = Math.round(Number(authData.defaults.triage_threshold) * 100);
      }
      if (authData.defaults.do_skull_strip != null) {
        state.doSkullStrip = Boolean(authData.defaults.do_skull_strip);
      }
    }
    const adminBtn = $('#nav-admin-btn');
    if (adminBtn) adminBtn.hidden = !isAdminUser();
    const badge = $('#user-badge');
    if (badge && state.currentUser) {
      badge.textContent = state.currentUser.username + (isAdminUser() ? ' · ADMIN' : '');
      badge.title = 'Signed in as ' + state.currentUser.email + ' (' + (state.currentUser.role || 'researcher') + ')';
    }
  } catch {
    return;
  }

  render();
  checkHealth();
  loadRealPialMesh();
  await Promise.all([loadSamples(), loadUserHistory()]);
}

bootWorkstation();
