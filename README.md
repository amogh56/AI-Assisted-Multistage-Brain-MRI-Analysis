# NeuroScan AI: End-to-End Brain Tumor MRI Detection, Precision Segmentation, Volumetry & Explainability

A complete, production-grade clinical AI decision support system integrating:
- **Phase 1: Environment Setup & Dataset Exploration**: 9,215 MRI scans audited across 2D slices and 3D NIfTI volumes.
- **Phase 2: Preprocessing Pipeline**: Adaptive skull-stripping, $256 \times 256$ resampling, dual interpolation, foreground Z-score normalization.
- **Phase 3: Stage 1 Tumor Triage Model**: ResNet-18 classifier achieving **99.54% Accuracy** and **100% Recall (0 False Negatives)** on 1,311 test cases.
- **Phase 4: Stage 2 Precision Segmentation**: Modular 2D U-Net trained with compound Dice + BCE loss achieving up to **0.799 DSC**.
- **Phase 5: Quantification & Explainable AI**: Physical voxel morphometry ($cm^3$, $cm^2$, centroid, max diameter) and Grad-CAM visual attention heatmaps.
- **Phase 6: Full-Stack Integration & Dashboards**: FastAPI backend microservice (`POST /analyze`), Streamlit workstation, and modern glassmorphic web dashboard.

---

## 📁 Repository Structure

```
.
├── config.py                     # Central paths, dimensions (256x256), and device setup (MPS/CUDA/CPU)
├── requirements.txt              # Core dependencies (torch, torchvision, monai, nibabel, fastapi, streamlit, etc.)
├── venv/                         # Dedicated Python 3.9 virtual environment
├── app.py                        # FastAPI production application entrypoint
├── app_streamlit.py              # Streamlit interactive clinical workstation
├── frontend/                     # Modern Glassmorphic Web App (HTML/CSS/JS)
│   ├── index.html                # Multi-viewport dashboard with drag-and-drop
│   ├── css/style.css             # Dark-theme glassmorphism stylesheet
│   └── js/main.js                # Asynchronous API interaction controller
├── DATASET/                      # Multi-Modal Brain MRI Dataset
│   ├── Segmentation/             # 2,192 image-mask pairs (Glioma, Meningioma, Pituitary)
│   └── classification/           # 7,023 triage scans (Training & Testing)
├── checkpoints/                  # Saved model weights
│   ├── best_triage_model.pth     # Trained ResNet-18 triage classifier
│   └── best_model.pth            # Trained 2D U-Net segmentation network
├── src/
│   ├── api/app.py                # FastAPI REST API implementation
│   ├── data/                     # Inspection, dataset loader & synchronous transforms
│   ├── models/                   # ResNet-18 Triage, 2D U-Net & hybrid Dice-BCE loss
│   ├── preprocessing/            # Skull-stripping & Z-score normalization
│   ├── quantification/           # Voxel spacing extraction & volumetry engine (cm³)
│   ├── training/                 # Model trainers with MPS acceleration
│   └── xai/                      # Grad-CAM hooks and overlay synthesis
├── scripts/
│   ├── inspect_data.py           # Phase 1 CLI data audit
│   ├── run_preprocessing.py      # Phase 2 CLI preprocessing demo
│   ├── train_triage.py           # Phase 3 Stage 1 training script
│   ├── train_segmentation.py     # Phase 4 Stage 2 U-Net training script
│   ├── run_xai_and_volumetry.py  # Phase 5 Volumetry & Grad-CAM visualizer
│   └── test_end_to_end.py        # Automated end-to-end integration test
├── tests/                        # 26 automated unit and endpoint tests
│   ├── test_preprocessing.py
│   ├── test_dataloader.py
│   ├── test_triage_model.py
│   ├── test_unet_model.py
│   ├── test_xai_volumetry.py
│   └── test_api.py
├── outputs/                      # Generated figures & API analysis runs
├── PROJECT_FINAL_REPORT.md       # Comprehensive evaluation and technical report
├── PRESENTATION_SLIDES.md        # Academic and evaluation slide deck
└── presentation_slides.html      # Interactive presentation slide deck with arrow navigation
```

---

## ⚡ Quick Start

### 1. Environment Setup
```bash
# Clone and enter directory
cd "mini project"

# Activate Python virtual environment
source venv/bin/activate

# Install dependencies if necessary
pip install -r requirements.txt
```

### 2. Run Automated Verification Tests
```bash
# Run all 26 unit and endpoint tests
python -m unittest discover tests

# Run end-to-end multi-stage pipeline integration test
python scripts/test_end_to_end.py
```

### 3. Launch Dashboards

#### Option A: FastAPI & Modern Glassmorphic Web Dashboard
```bash
python app.py
```
- **Web Dashboard**: Navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive Swagger API Docs**: Navigate to [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

#### Option B: Streamlit Clinical Workstation
```bash
streamlit run app_streamlit.py --server.port 8501
```
- Open browser at [http://localhost:8501](http://localhost:8501)

#### Option C: Interactive Presentation Slide Deck
- Open [presentation_slides.html](file:///Users/amoghyalameli/Work/mini%20project/presentation_slides.html) in any web browser. Use **Left / Right Arrow keys** or **Spacebar** to navigate slides.

---

## 📊 End-to-End Benchmark Results

| Diagnostic Case | Category | Posterior Probability | Stage 1 Verdict | Positive Voxels | In-Plane Area ($cm^2$) | Estimated Volume ($cm^3$) | Max Dimension |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `enh_2057.png` | **Glioma** | **95.1%** | **TUMOR POSITIVE** | 326 | 3.26 | **0.978** | 32.6 mm |
| `enh_610.png` | **Meningioma** | **84.1%** | **TUMOR POSITIVE** | 4 | 0.04 | **0.012** | 3.2 mm |
| `enh_1204.png` | **Pituitary** | **94.9%** | **TUMOR POSITIVE** | 9 | 0.09 | **0.027** | 3.2 mm |
| `enh_Tr-no_0593.jpg` | **Healthy** | **0.2%** | **HEALTHY NEGATIVE** | 0 | 0.00 | **0.000** | 0.0 mm |

---

## 🛠️ API Reference

### `POST /analyze`
Accepts a multipart file upload (`.png`, `.jpg`, `.nii`, `.nii.gz`) and optional acquisition parameters:
- `file`: MRI image file.
- `spacing_x`: In-plane pixel spacing in mm (default: `1.0`).
- `spacing_y`: In-plane pixel spacing in mm (default: `1.0`).
- `slice_thickness_z`: Slice thickness in mm (default: `3.0`).
- `do_skull_strip`: Boolean (default: `true`).
- `triage_threshold`: Detection threshold (default: `0.5`).

**Sample Response Payload**:
```json
{
  "analysis_id": "8b51ef94",
  "filename": "glioma_scan.png",
  "triage": {
    "is_tumor_present": true,
    "confidence_score": 0.9512,
    "confidence_percent": 95.12,
    "decision": "TUMOR DETECTED (POSITIVE)",
    "model_backbone": "resnet18"
  },
  "volumetry": {
    "has_tumor": true,
    "pixel_count": 326,
    "voxel_spacing_mm": [1.0, 1.0, 3.0],
    "area_cm2": 3.26,
    "volume_cm3": 0.978,
    "max_diameter_mm": 32.6,
    "centroid": [158, 119]
  },
  "images": {
    "raw_scan": "data:image/png;base64,...",
    "gradcam_heatmap": "data:image/png;base64,...",
    "segmentation_mask": "data:image/png;base64,...",
    "segmentation_overlay": "data:image/png;base64,..."
  }
}
```
