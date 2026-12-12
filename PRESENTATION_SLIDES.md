# AI-Assisted Multistage Brain MRI Analysis Using Deep Learning for Tumor Detection, Segmentation, Quantification and Explainable Visualization
### Mini-Project Presentation Deck (VTU Belagavi)
**Institution:** B.V.V. Sangha’s Biluru Gurubasava Mahaswamiji Institute of Technology, Mudhol (BGMITM)  
**Department:** Department of Artificial Intelligence and Machine Learning  
**PowerPoint File:** [`NeuroVision_AI_Presentation.pptx`](./NeuroVision_AI_Presentation.pptx) (Generated via `scripts/generate_ppt.py`)  
**Project Team:**
- **Bhagyashree Ninganoor** (`2LB24AI010`) — *Team Leader*
- **Rakshita Patil** (`2LB24AI029`) — *Team Member*
- **Amogh Yalameli** (`2LB24AI003`) — *Team Member*
- **Karthik Beerannavar** (`2LB24AI017`) — *Team Member*

---

## Slide 1: Introduction
- **Clinical Context:** Primary brain tumors (Glioma, Meningioma, Pituitary Adenoma) require rapid, accurate MRI diagnosis for surgical and radiotherapy planning.
- **MRI & Manual Bottleneck:** MRI provides high soft-tissue contrast, but manual delineation across axial slices is slow and suffers from >15% inter-observer variability.
- **NeuroVision AI Solution:**
  - **Stage 1:** Radiological quality validation (`validate_brain_mri`), Otsu skull-stripping, `256 × 256` Z-score normalization.
  - **Stage 2:** ResNet-18 binary screening + universal 4-class pathological subtyping.
  - **Stage 3 & 4:** 2D U-Net lesion segmentation and physical `cm³` / `cm²` volumetry.
  - **Stage 5 & 6:** Grad-CAM Layer4 saliency, interactive 3D brain explorer, and SQLite-authenticated multi-user FastAPI web workstation.

---

## Slide 2: Problem Statement
- **Core Statement:** Conventional brain MRI review is time-consuming and lacks automated spatial boundary localization, while standalone black-box classifiers fail to report physical tumor volume (`cm³`), guard against non-MRI uploads, or provide user-isolated clinical persistence.
- **Challenges & Targets:**
  - Eliminate missed detections during screening (**100% triage recall**).
  - Compute real-world tumor volume (`cm³`) from voxel spacing (`Δx × Δy × Δz`) rather than raw pixel counts.
  - Block non-radiological inputs (screenshots, photos) before deep-learning inference.
  - Provide visual explainability (Grad-CAM) inside an authenticated multi-user Hospital Light web workstation.

---

## Slide 3: Abstract
NeuroVision AI is an end-to-end, AI-assisted multistage brain MRI analysis system integrating radiological input validation, tumor detection, subtyping, segmentation, quantitative volumetry, and explainable visualization. Input scans pass through a Stage 1 quality gate, Otsu skull-stripping, resizing (`256 × 256`), and foreground Z-score normalization. A modified ResNet-18 binary triage network screens scans (**99.54% test accuracy, 100% recall**), paired with a universal 4-class ResNet-18 classifying Glioma, Meningioma, Pituitary Tumor, and Healthy Controls (**96.80% validation accuracy**). For positive scans, a 2D U-Net delineates tumor margins (**0.799 best slice Dice**) and quantifies physical volume (`cm³`), surface area (`cm²`), centroid, and max caliper diameter (`mm`), alongside Grad-CAM Layer4 heatmaps inside a FastAPI + SQLite authenticated web workstation (**33/33 automated tests passing**).

---

## Slide 4: Literature Survey
| Sl. No. | Author(s) & Year | Methodology | Key Contribution |
| :---: | :--- | :--- | :--- |
| 1 | Pereira et al. (2016) | CNN + Data Augmentation | Learned MRI patch features and expanded training diversity via augmentation |
| 2 | Ronneberger et al. (2015) | U-Net Architecture | Symmetric encoder–decoder with skip connections preserving fine boundaries |
| 3 | Havaei et al. (2017) | Two-Pathway Neural Network | Fused local appearance with wider context for brain tumor labeling |
| 4 | Kamnitsas et al. (2017) | Multiscale 3D CNN + CRF | Processed 3D multi-scale context refined via conditional random fields |
| 5 | Işın et al. (2016) | Literature Review | Reviewed deep learning methods vs. manual MRI delineation challenges |
| 6 | Isensee et al. (2021) | nnU-Net | Self-configuring preprocessing and training pipeline for biomedical segmentation |
| 7 | Selvaraju et al. (2017) | Grad-CAM | Gradient-weighted class activation heatmaps for visual CNN interpretability |
| 8 | Menze et al. (2015) | BraTS Benchmark | Standardized dataset and evaluation protocol against expert annotations |

---

## Slide 5: Use Case Diagram
- **Diagram File:** [`outputs/ppt_usecase.png`](./outputs/ppt_usecase.png)
- **Actors:**
  - **Clinician / Researcher:** Registers/logs in, uploads MRI or picks benchmark scans, adjusts voxel spacing, inspects 3D Brain Explorer & Grad-CAM, reviews per-account scan history, and exports PDF/JSON reports.
  - **Auth & SQLite Session DB:** Verifies PBKDF2-SHA256 credentials, issues `HttpOnly` session cookies (`nv_session`), and isolates `scan_runs` by `user_id`.
  - **PyTorch AI Pipeline:** Runs Stage 1 validation, ResNet-18 triage/subtyping, 2D U-Net segmentation, volumetry, and Grad-CAM.

---

## Slide 6: Flow Diagram
- **Diagram File:** [`outputs/ppt_flow.png`](./outputs/ppt_flow.png)
- **Pipeline Steps:**
  `Login / Register (/login)` → `MRI Upload / Benchmark Selection` → `Stage 1 MRI Quality Gate` *(if invalid → Guardrail Rejection Alert)* → `Otsu Skull-Strip + 256×256 Z-Score` → `Stage 2: ResNet-18 Binary Triage & 4-Class Subtyping` → `Stage 3: 2D U-Net Mask` + `Stage 4: Volumetry (cm³)` + `Stage 5: Grad-CAM Layer4` → `Stage 6: Save User SQLite scan_runs → Dashboard, 3D Viewer & PDF Report`.

---

## Slide 7: ER Diagram
- **Diagram File:** [`outputs/ppt_er.png`](./outputs/ppt_er.png)
- **Database Engine:** SQLite (`outputs/neurovision.db`, managed by `src/api/auth_db.py`)
- **Entities & Relationships:**
  - **`USERS` (1) ──< (N) `SESSIONS`:** `id` links to `user_id` storing opaque 7-day session tokens.
  - **`USERS` (1) ──< (N) `SCAN_RUNS`:** `id` links to `(analysis_id, user_id)` ensuring every user has isolated MRI scan history and reports.
  - **`SCAN_RUNS` (1) ──< (1..4) `AI_ARTIFACTS`:** Links `analysis_id` to `raw.png`, `mask.png`, `seg_overlay.png`, and `gradcam_overlay.png` in `outputs/api_runs/`.

---

## Slide 8: Hardware and Software Requirements
- **Hardware Requirements:**
  - **Processor:** Multi-core x86_64 or Apple Silicon (M1–M4) CPU
  - **GPU / Accelerator:** Apple Silicon MPS or NVIDIA CUDA GPU (6–8 GB VRAM for training; CPU supported for inference)
  - **Memory (RAM):** Minimum 8 GB (16 GB recommended for dataset training)
  - **Storage:** 10+ GB free SSD space for 9,215 MRI images, checkpoints, and run artifacts
- **Software Requirements:**
  - **OS & Runtime:** macOS / Linux / Windows, Python 3.9+ (`venv`)
  - **Deep Learning & Imaging:** PyTorch, MONAI, OpenCV, NumPy, Pillow, NiBabel, Matplotlib
  - **Backend, Auth & UI:** FastAPI, Uvicorn, Pydantic, SQLite3, Streamlit, HTML5 / CSS3 / ES6 JS

---

## Slide 9: Technologies Used
- **Deep Learning & Explainability:** PyTorch, MONAI, ResNet-18 (binary triage & 4-class classifier), 2D U-Net (`L_Dice + L_BCE`), Grad-CAM (`layer4[-1]`)
- **Image Processing & Volumetry:** OpenCV Otsu thresholding, `256 × 256` dual interpolation, foreground Z-score normalization, physical voxel volume calculation (`cm³`, `cm²`, centroid, caliper diameter)
- **Backend & Security:** FastAPI, Uvicorn, SQLite (`neurovision.db`), salted PBKDF2-SHA256 hashing, `HttpOnly` `nv_session` cookies
- **Frontend & UI:** Hospital Light 10-view Web Workstation (+ multi-theme switcher), HTML5 Canvas rotatable 3D brain mesh & Tumor Lens, client-side PDF export, and Streamlit dashboard

---

## Slide 10: Advantages and Disadvantages
- **Advantages:**
  - **100% Triage Recall** on held-out test scans (zero missed tumor cases) + **96.80%** 4-class validation accuracy.
  - Combines **Grad-CAM visual explanations**, **U-Net segmentation**, and **physical cm³ volume** in one view.
  - **Stage 1 Quality Gate** rejects non-MRI uploads automatically.
  - **True End-to-End Security:** Account-isolated SQLite persistence and ~18 ms slice inference on Apple Silicon MPS.
- **Disadvantages / Limitations:**
  - Current U-Net segments single **2D axial/coronal/sagittal slices** rather than full 3D volumetric stacks.
  - Processes single-sequence images rather than simultaneously fusing 4 BraTS modalities (`T1, T1ce, T2, FLAIR`).
  - Produces a binary lesion mask without splitting necrosis, enhancing core, and peritumoral edema.
  - NIfTI/DICOM headers are inspected locally while live server inference uses 2D PNG/JPG slices.

---

## Slide 11: Future Scope
1. **True 3D Volumetric & Multimodal Segmentation:** Extend 2D U-Net to 3D U-Net / SegResNet over T1, T1ce, T2, and FLAIR volumes with tumor sub-compartment segmentation.
2. **Hospital PACS & DICOMweb Integration:** Connect directly to Orthanc/hospital PACS servers via `WADO-RS` / `STOW-RS`.
3. **Automated RANO/RECIST Progression:** Link multi-visit scans to calculate tumor doubling time and clinical treatment response grades automatically.
4. **Federated Learning & Uncertainty Calibration:** Multi-center privacy-preserving model updates, confidence calibration alerts, and PostgreSQL + RBAC enterprise scaling.

---

## Slide 12: Conclusion
- **NeuroVision AI** delivers an end-to-end, clinically transparent Brain MRI workstation spanning radiological validation, ResNet-18 binary screening (`99.54%` accuracy / `100%` recall), 4-class subtyping (`96.80%` val accuracy), 2D U-Net segmentation (`0.799` Dice), physical volumetry (`cm³`), and Grad-CAM explainability.
- Backed by a clean **Hospital Light** web UI, interactive **3D Brain Explorer**, **FastAPI + SQLite** user isolation, and **33/33 passing unit & E2E tests**, the project establishes a strong foundation for scalable neuro-oncology decision support.
