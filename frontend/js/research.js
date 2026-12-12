/**
 * NeuroVision AI — Interactive Research Notebook Module
 * Literature Survey, Objectives, 6-Stage Methodology, Voxel Calculator, and Figure 3.1 Flowchart.
 */
'use strict';

const studies = [
  ['Pereira et al. (2016)', 'CNN with data augmentation', 'Learned segmentation features from MRI patches and expanded training diversity through spatial augmentation.'],
  ['Ronneberger et al. (2015)', 'U-Net', 'Linked encoder and decoder features through skip connections to recover fine boundaries in biomedical images.'],
  ['Havaei et al. (2017)', 'Two-pathway neural network', 'Combined local texture appearance with wider spatial context to label brain tumor subregions.'],
  ['Kamnitsas et al. (2017)', 'Multiscale 3D CNN and CRF', 'Processed 3D context across scales and refined lesion boundaries with a conditional random field.'],
  ['Işın et al. (2016)', 'Literature review', 'Reviewed deep-learning approaches to brain tumor segmentation and limitations of manual delineation.'],
  ['Isensee et al. (2021)', 'nnU-Net', 'Automatically adapted preprocessing, architecture, and training schedules to dataset fingerprints.'],
  ['Selvaraju et al. (2017)', 'Grad-CAM', 'Used class-specific gradients on convolutional feature maps to localize discriminative regions behind CNN predictions.'],
  ['Menze et al. (2015)', 'BraTS benchmark', 'Established a standardized benchmark for evaluating brain tumor segmentation against expert annotations.']
];

const methods = [
  ['Data ingestion and preprocessing', 'MRI series → standardized tensor', 'Run Stage 1 MRI quality validation to screen out non-radiological files, apply optional Otsu skull stripping, spatial standardization (256×256), and Z-score intensity normalization.', 'upload', 'Open Upload Studio'],
  ['Tumor detection and triage', 'Standardized volume → triage + 4-class subtype', 'ResNet-18 binary triage estimates tumor presence and confidence, paired with universal 4-class pathological subtyping (Glioma, Meningioma, Pituitary, No Tumor).', 'pipeline', 'Inspect Live Pipeline'],
  ['Precision tumor segmentation', 'Suspicious case → U-Net lesion mask', 'A 2D U-Net delineates tumor pixels when Stage 2 triage flags pathology, returning both raw masks and bounding-box / centroid overlays.', 'workspace', 'Open MRI Analysis'],
  ['Quantitative tumor volumetry', 'Mask + voxel spacing → physical volume in cm³', 'Count segmented lesion voxels, multiply by voxel dimensions (Δx × Δy × Δz in mm³), and divide by 1,000 to report volume in cm³, area in cm², and max caliper diameter.', 'viewer', 'Explore 3D Viewer'],
  ['Explainable visualization', 'ResNet-18 Layer4 gradients → Grad-CAM heatmap', 'Compute spatial activation weights over the final convolutional block and overlay the heatmap onto the MRI to verify anatomical focus alignment.', 'explain', 'Inspect Grad-CAM'],
  ['Full-stack workstation & reporting', 'Unified FastAPI backend → research report', 'Consolidates all metrics, 4-panel imaging, progression comparison, and machine-readable JSON/PDF export into one browser workstation.', 'reports', 'Open Reports']
];

const software = [
  ['Python 3.9+', 'Core pipeline orchestration and FastAPI service'],
  ['PyTorch', 'ResNet-18 binary triage, 4-class classifier, and 2D U-Net inference'],
  ['MONAI & OpenCV', 'Medical image resizing, Otsu masking, and overlay rendering'],
  ['NumPy', 'Voxel morphology, caliper diameter, and cm³ volume quantification'],
  ['Grad-CAM', 'Layer4 visual saliency explanations aligned to input scans'],
  ['FastAPI & Uvicorn', 'Asynchronous inference endpoints (/health, /samples, /analyze)'],
  ['Modern HTML/CSS/Canvas', 'Interactive 3D tumor explorer, split lens, and responsive reporting']
];

function researchTable(caption, headers, rows) {
  return (
    '<div class="tablewrap" tabindex="0" role="region" aria-label="' + caption + '">' +
      '<table>' +
        '<thead><tr>' + headers.map((h) => '<th scope="col">' + h + '</th>').join('') + '</tr></thead>' +
        '<tbody>' +
          rows.map((row, i) => (
            '<tr><td>' + (i + 1) + '</td>' + row.map((cell) => '<td>' + cell + '</td>').join('') + '</tr>'
          )).join('') +
        '</tbody>' +
      '</table>' +
    '</div>'
  );
}

function researchNotebook() {
  const flowNodes = [
    [320, 28, 'MRI Upload / Preset'],
    [320, 85, 'Stage 1: Quality Gate + Preprocess'],
    [320, 143, 'Stage 2: ResNet-18 Triage + 4-Class'],
    [150, 210, 'Stage 3–4: U-Net + Volumetry'],
    [490, 210, 'Stage 5: Grad-CAM Layer4'],
    [320, 280, 'Stage 6: Interactive Workstation & PDF']
  ];

  const flow = (
    '<figure>' +
      '<svg viewBox="0 0 640 315" role="img" aria-label="Figure 3.1: MRI preprocessing leads to ResNet-18 triage, routing suspicious scans to U-Net segmentation and volumetry alongside Grad-CAM visualization and dashboard reporting.">' +
        '<g stroke="var(--cyan)" stroke-width="2" fill="none">' +
          '<path d="M320 46v21m0 36v22m0 36v13H150v18m170-18h170v18M150 228v22h170v12m170-34v22H320" />' +
        '</g>' +
        flowNodes.map(([x, y, label]) => (
          '<g>' +
            '<rect x="' + (x - 134) + '" y="' + (y - 18) + '" width="268" height="36" rx="10" fill="var(--chip-bg)" stroke="var(--line-strong)" />' +
            '<text x="' + x + '" y="' + (y + 5) + '" text-anchor="middle" fill="var(--text)" font-size="13.5" font-weight="600">' + label + '</text>' +
          '</g>'
        )).join('') +
      '</svg>' +
      '<figcaption>Figure 3.1 · Multistage Brain MRI Analysis and Explainable Reporting Pipeline</figcaption>' +
    '</figure>'
  );

  return (
    '<div class="notebook stack">' +
      '<section class="card">' +
        '<h2>1. Literature Survey</h2>' +
        researchTable('Literature Survey of Brain Tumor MRI Studies', ['Sl. No.', 'Author(s) & Year', 'Methodology', 'Contribution'], studies) +
        '<h3>1.1 Overall summary</h3>' +
        '<p>Deep learning segmentation studies combine multi-scale local features with encoder-decoder skip connections. Standardized benchmarks like BraTS enable reproducible evaluation, while Grad-CAM exposes spatial evidence behind classification decisions.</p>' +
        '<h3>1.2 Research gap</h3>' +
        '<p>A scalar classification score alone leaves two critical clinical questions unanswered: where precisely the predicted lesion resides, and how much physical space it occupies. NeuroVision links binary triage, 4-class subtyping, U-Net masking, cm³ volumetry, and Grad-CAM onto one synchronized case.</p>' +
      '</section>' +

      '<section class="card">' +
        '<h2>2. Objectives</h2>' +
        '<h3>2.1 Main objective</h3>' +
        '<p>Develop an end-to-end AI-assisted Brain MRI analysis platform combining tumor detection, precision segmentation, physical volume estimation, and explainable visualization.</p>' +
        '<h3>2.2 Specific objectives</h3>' +
        '<ol>' +
          '<li>Validate radiological inputs (Stage 1 Quality Gate) and standardize MRI slices via Otsu skull stripping, resizing, and Z-score normalization.</li>' +
          '<li>Screen scans with a trained ResNet-18 binary triage classifier and identify tumor subtype (Glioma, Meningioma, Pituitary, No Tumor).</li>' +
          '<li>Delineate lesion margins with a 2D U-Net segmentation network.</li>' +
          '<li>Quantify physical tumor volume in cm³, surface area in cm², centroid coordinates, and max caliper diameter in mm.</li>' +
          '<li>Render Grad-CAM Layer4 heatmaps aligned to the segmentation overlay.</li>' +
          '<li>Deliver interactive browser exploration, progression tracking, and print/PDF reporting via FastAPI.</li>' +
        '</ol>' +
      '</section>' +

      '<section class="card">' +
        '<h2>3. Methodology &amp; Interactive Experiment</h2>' +
        methods.map(([name, io, body, page, action], i) => (
          '<details>' +
            '<summary>Stage ' + (i + 1) + ' · ' + name + '</summary>' +
            '<p class="cyan">' + io + '</p>' +
            '<p>' + body + '</p>' +
            '<button type="button" data-page="' + page + '">' + action + '</button>' +
          '</details>'
        )).join('') +
        '<h3>Voxel measurement experiment</h3>' +
        '<p>Adjust segmented pixel count or physical voxel spacing to verify how slice thickness (Δz) and in-plane resolution (Δx, Δy) scale physical tumor volume:</p>' +
        '<div class="controlbar">' +
          ['Tumor voxels', 'Δx (mm)', 'Δy (mm)', 'Δz (mm)'].map((label, i) => (
            '<label>' + label + ' <input class="voxel" type="number" min="' + (i ? '0.1' : '0') + '" step="' + (i ? '0.1' : '1') + '" value="' + (i === 0 ? 4140 : i === 3 ? 3.0 : 1.0) + '"></label>'
          )).join('') +
        '</div>' +
        '<output id="voxel-output" aria-live="polite">4,140 × 1 × 1 × 3 ÷ 1,000 = 12.42 cm³</output>' +
        '<h3>3.1 System flowchart</h3>' +
        flow +
        '<div class="actions">' +
          '<a class="button" href="/presentation" target="_blank" rel="noopener">Open Defense Slides</a>' +
          '<a class="button" href="/flowchart" target="_blank" rel="noopener">Open Raw SVG Flowchart</a>' +
          '<a class="button" href="/docs" target="_blank" rel="noopener">FastAPI Swagger Docs</a>' +
        '</div>' +
      '</section>' +

      '<section class="card">' +
        '<h2>4. Software Stack, Dataset &amp; Project Team</h2>' +
        researchTable('Software and Technology Stack', ['Sl. No.', 'Software / Technology', 'Purpose'], software) +
        '<h3>4.1 Dataset &amp; Academic Attribution</h3>' +
        '<p>Trained and validated using curated BraTS / Figshare &amp; Masoud Brain Tumor MRI datasets (Glioma, Meningioma, Pituitary, and Healthy Control scans) with separate patient splits.</p>' +
        '<p><strong>Department of Artificial Intelligence &amp; Machine Learning</strong> · B.V.V. Sangha’s Biluru Gurubasava Mahaswamiji Institute of Technology (BGMIT), Mudhol (VTU Belagavi). Team: Bhagyashree Ninganoor, Rakshita Patil, Amogh Yalameli, Karthik Beerannavar.</p>' +
      '</section>' +
    '</div>'
  );
}

document.addEventListener('input', (event) => {
  if (!event.target.matches('.voxel')) return;
  const inputs = [...document.querySelectorAll('.voxel')];
  const values = inputs.map((el) => el.valueAsNumber);
  const ok = inputs.every((el) => el.value !== '' && el.validity.valid) && values.every(Number.isFinite);
  const out = document.getElementById('voxel-output');
  if (!out) return;
  out.textContent = ok
    ? values.map((v, i) => (i === 0 ? v.toLocaleString() : v)).join(' × ') + ' ÷ 1,000 = ' + Number((values.reduce((a, b) => a * b, 1) / 1000).toPrecision(6)) + ' cm³'
    : 'Enter a non-negative voxel count and positive spacing values in millimetres.';
});
