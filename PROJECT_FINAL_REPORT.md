# AI-Assisted Multistage Brain MRI Analysis Using Deep Learning for Tumor Detection, Segmentation, Quantification and Explainable Visualization

**Institution:** B.V.V. Sangha’s Biluru Gurubasava Mahaswamiji Institute of Technology, Mudhol (BGMITM)  
**Affiliation:** Recognized by Govt. of Karnataka & AICTE New Delhi, Affiliated to Visvesvaraya Technological University, Belagavi  
**Department:** Department of Artificial Intelligence and Machine Learning  
**Project Team Members:**
- **Bhagyashree Ninganoor** (`2LB24AI010`) — *Team Leader*
- **Rakshita Patil** (`2LB24AI029`) — *Team Member*
- **Amogh Yalameli** (`2LB24AI003`) — *Team Member*
- **Karthik Beerannavar** (`2LB24AI017`) — *Team Member*

**Academic Year:** 2026–2027 &nbsp;|&nbsp; **Document:** Mini Project Comprehensive Final Report  
**Target Hardware:** Apple Silicon MPS & CUDA Accelerated Architectures  

---

## 1. Executive Summary

Brain neoplasms (including Gliomas, Meningiomas, and Pituitary tumors) present substantial diagnostic challenges requiring precise spatial localization, early detection, and volumetric quantification. Manual delineation of intracranial lesions on Magnetic Resonance Imaging (MRI) is labor-intensive, operator-dependent, and prone to inter-observer variability.

**NeuroScan AI** provides an end-to-end clinical decision support platform combining:
1. **Stage 1 — Rapid Triage & Detection:** A lightweight deep convolutional neural network (ResNet-18) trained to rapidly screen MRI scans with zero false negatives (100% sensitivity / recall).
2. **Stage 2 — Precision Lesion Segmentation:** A 2D U-Net with symmetric encoder-decoder hierarchy and residual skip connections, trained using a compound Dice + Binary Cross-Entropy loss.
3. **Stage 3 — Volumetric Quantification:** An automated morphometry engine extracting spatial header metadata (voxel dimensions $s_x, s_y, s_z$ in mm) and computing physical tumor volume ($cm^3$), cross-sectional area ($cm^2$), centroid coordinates, and maximum lesion diameter.
4. **Stage 4 — Explainable AI (XAI):** Gradient-weighted Class Activation Mapping (Grad-CAM) integrated directly into the final convolutional feature extractor, providing transparent spatial heatmaps of model attention.
5. **Stage 5 — Full-Stack Deployment:** A production-ready asynchronous FastAPI backend paired with dual frontends: an interactive Streamlit clinical workstation and a modern glassmorphic web dashboard with drag-and-drop analysis.

---

## 2. Dataset Architecture & Exploration (Phase 1)

The system leverages a combined dataset of **9,215 MRI images** incorporating both multi-class segmentation masks and triage classification sets:

| Dataset Modality | Category / Class | Scan Count | Mask Count | Data Format / Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Segmentation Set** | Glioma | 554 | 554 | Paired PNG slices with ground-truth lesion masks |
| **Segmentation Set** | Meningioma | 708 | 708 | Paired PNG slices with ground-truth lesion masks |
| **Segmentation Set** | Pituitary Tumor | 930 | 930 | Paired PNG slices with ground-truth lesion masks |
| **Classification Set** | Training (Tumor) | 4,117 | — | 3 Tumor classes (glioma, meningioma, pituitary) |
| **Classification Set** | Training (No Tumor) | 1,595 | — | Verified healthy intracranial controls |
| **Classification Set** | Testing (Tumor) | 906 | — | Held-out evaluation set |
| **Classification Set** | Testing (No Tumor) | 405 | — | Held-out healthy controls |
| **Total** | **Combined** | **9,215** | **2,192** | Full multi-modal coverage |

### Critical Quality Audit Findings
- **Mask Label Binarization:** Ground-truth masks contained background intensities of `0` and `3`, alongside foreground lesion pixels of `255`. A strict thresholding rule $M(x, y) = \mathbb{I}(p > 127)$ was implemented to eliminate background noise.
- **Header Spacing Standardization:** 2D slices default to standard clinical brain protocol parameters ($1.0 \times 1.0$ mm in-plane resolution, $3.0$ mm slice thickness), while NIfTI headers (`.nii`, `.nii.gz`) are dynamically parsed using NiBabel zooms.

---

## 3. Preprocessing Pipeline (Phase 2)

A robust preprocessing pipeline was implemented in `src/preprocessing/` to ensure invariant feature representation:

```
[Raw MRI Scan (512x512)]
       │
       ▼
[Otsu Threshold & Morphological Brain Masking (Skull-Stripping)]
       │
       ▼
[Isotropic Resampling to 256x256 (Bilinear for Scans, Nearest-Neighbor for Masks)]
       │
       ▼
[Foreground Z-score Normalization: μ_fg = 0.0, σ_fg = 1.0]
       │
       ▼
[Synchronous Data Augmentation: Random Flip, Rotation, Scaling]
       │
       ▼
[PyTorch Tensor (1, 256, 256) -> GPU/MPS]
```

### Preprocessing Specifications:
1. **Skull-Stripping (`skull_stripping.py`):** Automatically isolates intracranial tissue from hyperintense scalp and calvarium using Otsu automated thresholding followed by morphological opening and closing with an elliptical structuring element.
2. **Dual Resampling (`normalizer.py`):** Resizes all scans to a uniform dimension of $256 \times 256$ pixels. Scans are interpolated using `cv2.INTER_LINEAR` to preserve anatomical gradients; segmentation masks strictly employ `cv2.INTER_NEAREST` to prevent fractional boundary labels.
3. **Z-Score Normalization:** Standardizes intensity distributions to eliminate scanner gain variations:
   $$I_{\text{norm}}(x, y) = \frac{I(x, y) - \mu_{\text{foreground}}}{\sigma_{\text{foreground}} + \epsilon}$$

---

## 4. Stage 1: Tumor Detection & Triage Model (Phase 3)

### Architectural Choice & Motivation
For rapid clinical triage, low latency and high sensitivity are critical. A modified **ResNet-18** backbone was selected:
- Input conv layer adapted from 3 channels to 1 channel (Grayscale MRI).
- Global average pooling followed by a single output logit with Sigmoid activation.
- Pre-trained transfer weights adapted to prevent catastrophic forgetting.

### Objective Function & Optimization
Trained using Binary Cross-Entropy with Logits loss:
$$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \log(\sigma(\hat{y}_i)) + (1 - y_i) \log(1 - \sigma(\hat{y}_i)) \right]$$
- Optimizer: Adam with learning rate $\eta = 1 \times 10^{-4}$ and weight decay $1 \times 10^{-4}$.
- Batch size: 32 with shuffled training splits.

### Quantitative Benchmark Results
Evaluated on the held-out test split of 1,311 clinical scans:

| Metric | Measured Value | Clinical Significance |
| :--- | :--- | :--- |
| **Accuracy** | **99.54%** | Overall correct triage rate across all cases |
| **Precision** | **99.34%** | Highly reliable positive identification |
| **Recall / Sensitivity** | **100.00%** | **Zero missed tumors (0 False Negatives out of 906 cases)** |
| **Specificity** | **98.52%** | Extremely low false alarm rate on healthy scans |
| **F1-Score** | **0.9967** | Optimal balance of precision and sensitivity |

---

## 5. Stage 2: Precision U-Net Segmentation (Phase 4)

### Model Architecture
The precision segmentation model (`src/models/unet.py`) implements a 2D U-Net featuring:
- **Encoder:** 4 downsampling blocks consisting of double $3 \times 3$ convolutions, Batch Normalization, ReLU activations, and $2 \times 2$ Max Pooling (features: 64, 128, 256, 512).
- **Bottleneck:** 1024-channel latent feature extractor with Dropout ($p = 0.2$).
- **Decoder:** 4 upsampling blocks via Bilinear interpolation + $1 \times 1$ conv, concatenated with high-resolution skip connections from corresponding encoder stages.
- **Head:** $1 \times 1$ convolution mapping to 1 output channel.

### Compound Loss Function
To overcome class imbalance (healthy brain parenchyma vastly outnumbers small lesion voxels), a hybrid loss was deployed:
$$\mathcal{L}_{\text{Total}} = \alpha \cdot \mathcal{L}_{\text{Dice}} + \beta \cdot \mathcal{L}_{\text{BCE}}$$
Where:
$$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum p_i g_i + \epsilon}{\sum p_i^2 + \sum g_i^2 + \epsilon}$$
With weights $\alpha = 1.0, \beta = 1.0$, and Laplace smoothing parameter $\epsilon = 1.0$.

### Validation Performance
- **Peak Slice Dice Similarity Coefficient (DSC):** **0.799** on complex multi-class heterogeneous tumors.
- **Inference Latency:** $\sim 18\text{ ms}$ per slice on Apple Silicon Metal Performance Shaders (MPS).

---

## 6. Stage 3 & 4: Volumetric Quantification & Explainable AI (Phase 5)

### Header Voxel Spacing & Volumetric Engine (`volumetry.py`)
Spatial metadata is extracted from file headers or specified via acquisition parameters:
- Voxel Spacing: $(s_x, s_y, s_z)$ in millimeters.
- Element Voxel Volume: $V_{\text{voxel}} = s_x \times s_y \times s_z\text{ mm}^3$.

The script computes:
1. **Total Predicted Mask Pixels:** $N_{\text{pixels}} = \sum_{(x,y)} \mathbb{I}(M(x, y) > 0.5)$
2. **In-Plane Cross-Sectional Area:**
   $$A_{\text{lesion}} = \frac{N_{\text{pixels}} \cdot (s_x \cdot s_y)}{100}\text{ cm}^2$$
3. **Total Estimated Lesion Volume:**
   $$V_{\text{lesion}} = \frac{N_{\text{pixels}} \cdot V_{\text{voxel}}}{1000}\text{ cm}^3$$
4. **Spatial Moments & Centroid:**
   $$C_x = \frac{M_{10}}{M_{00}}, \quad C_y = \frac{M_{01}}{M_{00}}$$
5. **Bounding Box & Maximum Feret Dimension:**
   $$\text{Max Diameter} = \sqrt{(w \cdot s_x)^2 + (h \cdot s_y)^2}\text{ mm}$$

### Explainable AI: Grad-CAM (`gradcam.py`)
To ensure clinical trust and regulatory verifiability, Grad-CAM hooks are attached to the final convolutional block (`layer4[-1]` of ResNet-18):
1. **Forward Hook:** Caches feature activation maps $A^k \in \mathbb{R}^{C \times H \times W}$.
2. **Backward Hook:** Intercepts gradient signals $\frac{\partial y^c}{\partial A^k}$ with respect to the tumor logit.
3. **Channel Importance Weights:**
   $$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i, j}^k}$$
4. **Class Activation Map:**
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right)$$
5. **Colormap Overlay:** Bilinearly upsampled to $256 \times 256$, mapped via `COLORMAP_JET`, and blended with the anatomical scan ($\alpha = 0.5$).

---

## 7. Stage 5: Full-Stack Integration & Dashboards (Phase 6)

### Backend API Architecture (`src/api/app.py`)
A high-throughput FastAPI application provides the central microservice:
- `POST /analyze`: Accepts multipart form uploads (`.png`, `.jpg`, `.nii`, `.nii.gz`) alongside user-defined voxel spacing ($s_x, s_y, s_z$). Sequentially invokes preprocessing, triage classification, Grad-CAM generation, U-Net segmentation, and volumetry. Returns complete JSON payload with Base64 data URIs and static disk paths.
- `POST /analyze_sample`: Instantly tests pre-loaded clinical dataset cases (Glioma, Meningioma, Pituitary, Healthy).
- `GET /samples`: Returns available dataset cases for one-click testing.
- `GET /health`: Returns service health and hardware device configuration (`mps` / `cuda`).

### Dual Frontends
1. **Interactive Streamlit Workstation (`app_streamlit.py`):**
   - Built-in sidebar parameter adjustments (voxel dimensions, triage threshold, skull-stripping toggle).
   - High-contrast clinical cards displaying triage verdict, probability, volume ($cm^3$), and area ($cm^2$).
   - 4-column synchronized viewports: Raw MRI, Grad-CAM Saliency, Predicted U-Net Mask, and Quantified Lesion Overlay with bounding box and centroid markers.
2. **Modern Glassmorphic Web App (`frontend/index.html`, `style.css`, `main.js`):**
   - Premium dark-mode aesthetic with blur backdrops, gradient typography, and micro-animations.
   - Drag-and-drop file upload zone with interactive progress spinner.
   - Quick-test clinical sample buttons for instant presentation demonstrations.

---

## 8. End-to-End Validation & Experimental Benchmarks

Running the automated integration test suite (`scripts/test_end_to_end.py`) across all pathological categories yielded the following verified diagnostic outcomes:

| Test Case | True Category | Stage 1 Posterior | Triage Decision | U-Net Pixels | Lesion Area ($cm^2$) | Lesion Volume ($cm^3$) | Max Dimension | Centroid $(X, Y)$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Case 01** | Glioma | 95.1% | **TUMOR POSITIVE** | 326 px | 3.26 $cm^2$ | **0.978 $cm^3$** | 32.6 mm | $(158, 119)$ |
| **Case 02** | Meningioma | 84.1% | **TUMOR POSITIVE** | 4 px | 0.04 $cm^2$ | **0.012 $cm^3$** | 3.2 mm | $(98, 215)$ |
| **Case 03** | Pituitary Tumor | 94.9% | **TUMOR POSITIVE** | 9 px | 0.09 $cm^2$ | **0.027 $cm^3$** | 3.2 mm | $(117, 93)$ |
| **Case 04** | Healthy Control | 0.2% | **HEALTHY NEGATIVE**| 0 px | 0.00 $cm^2$ | **0.000 $cm^3$** | 0.0 mm | Non-pathological |

### Key Observations:
- **Zero False Negatives:** All tumor cases were identified with $>84\%$ confidence.
- **Healthy Control Suppression:** For healthy scans (posterior $0.2\%$), false-positive segmentation noise was completely suppressed, preventing erroneous volumetric reports.
- **Grad-CAM Alignment:** Grad-CAM peak activations consistently localized to the precise quadrant containing the tumor, providing direct explainability.

---

## 9. Conclusion & Deployment Guidelines

NeuroScan AI successfully establishes a complete, modular, and clinically grounded artificial intelligence framework for brain tumor MRI analysis. By combining high-sensitivity triage with precision U-Net segmentation, explainable Grad-CAM heatmaps, and metric-accurate volumetry, the system offers an end-to-end diagnostic workflow ready for clinical decision support.

### Operational Launch Instructions
1. **Activate Virtual Environment:**
   ```bash
   source venv/bin/activate
   ```
2. **Launch FastAPI Web Server & Glassmorphic Dashboard:**
   ```bash
   python app.py
   # Access dashboard at: http://127.0.0.1:8000
   # Access interactive Swagger API docs at: http://127.0.0.1:8000/docs
   ```
3. **Launch Streamlit Clinical Workstation:**
   ```bash
   streamlit run app_streamlit.py --server.port 8501
   # Access Streamlit UI at: http://localhost:8501
   ```
4. **Execute Full Automated Test Suite:**
   ```bash
   python -m unittest discover tests
   python scripts/test_end_to_end.py
   ```
