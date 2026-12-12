"""
AI-Assisted Multistage Brain MRI Analysis Using Deep Learning for Tumor Detection, Segmentation, Quantification and Explainable Visualization
Department of Artificial Intelligence and Machine Learning
B.V.V. Sangha’s Biluru Gurubasava Mahaswamiji Institute of Technology, Mudhol (VTU Belagavi)

Team Members:
- Bhagyashree Ninganoor (2LB24AI010) [Team Leader]
- Rakshita Patil (2LB24AI029)
- Amogh Yalameli (2LB24AI003)
- Karthik Beerannavar (2LB24AI017)
"""

import sys
import os
import base64
from pathlib import Path
from io import BytesIO

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import cv2
import numpy as np
from PIL import Image

import config
from src.api.app import run_full_pipeline, get_sample_scans

# ==========================================
# Page Configuration
# ==========================================
st.set_page_config(
    page_title="AI-Assisted Multistage Brain MRI Analysis — BGMIT AIML",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (Dark-themed clinical workstation aesthetic)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    
    /* Academic Header Banner */
    .vtu-banner {
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.4) 0%, rgba(15, 23, 42, 0.8) 100%);
        border: 1px solid rgba(59, 130, 246, 0.25);
        border-left: 5px solid #3b82f6;
        border-radius: 10px;
        padding: 16px 22px;
        margin-bottom: 24px;
    }
    
    .inst-name {
        font-size: 0.8rem;
        font-weight: 700;
        color: #60a5fa;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .dept-name {
        font-size: 0.9rem;
        font-weight: 600;
        color: #94a3b8;
        margin-top: 2px;
    }
    
    .project-header-title {
        font-size: 1.45rem;
        font-weight: 800;
        color: #ffffff;
        margin: 6px 0 4px 0;
        line-height: 1.3;
    }
    
    /* Stage Pill Badges */
    .stage-badge {
        display: inline-block;
        padding: 4px 11px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-right: 6px;
    }
    .badge-stage1 { background: #0369a1; color: #fff; }
    .badge-stage2 { background: #6d28d9; color: #fff; }
    .badge-stage3 { background: #047857; color: #fff; }
    .badge-stage4 { background: #b45309; color: #fff; }
    .badge-stage5 { background: #be185d; color: #fff; }
    
    /* Metric Cards */
    .metric-card {
        background: rgba(17, 24, 39, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 16px;
        backdrop-filter: blur(10px);
        margin-bottom: 12px;
    }
    
    .metric-title {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
    }
    
    .metric-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.7rem;
        font-weight: 700;
        margin: 4px 0;
        color: #ffffff;
    }
    
    .val-positive { color: #f43f5e !important; }
    .val-negative { color: #10b981 !important; }
    .val-cyan { color: #06b6d4 !important; }
    .val-amber { color: #f59e0b !important; }

    /* Team Sidebar Card */
    .team-box {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 12px;
        font-size: 0.85rem;
        margin-bottom: 16px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# Sidebar: Academic Info & Preprocessing Controls
# ==========================================
with st.sidebar:
    st.markdown("""
    <div class="team-box">
        <div style="font-weight:700; color:#60a5fa; font-size:0.85rem;">B.V.V. SANGHA’S BGMIT, MUDHOL</div>
        <div style="font-size:0.75rem; color:#94a3b8;">Affiliated to VTU Belagavi</div>
        <div style="font-size:0.8rem; font-weight:600; color:#e2e8f0; margin-top:4px;">Dept. of Artificial Intelligence & Machine Learning</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.subheader("👥 Project Team")
    st.markdown("""
    - **Bhagyashree Ninganoor** (`2LB24AI010`) — *Leader*
    - **Rakshita Patil** (`2LB24AI029`)
    - **Amogh Yalameli** (`2LB24AI003`)
    - **Karthik Beerannavar** (`2LB24AI017`)
    """)
    st.markdown("---")
    
    st.subheader("⚙️ Stage 1: Preprocessing & Voxel Settings")
    do_skull_strip = st.checkbox("Otsu Skull-Stripping (Brain Mask)", value=True, help="Removes non-brain calvarium and scalp tissue using Otsu thresholding and morphological operations.")
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        spacing_x = st.number_input("Δx In-Plane (mm)", value=1.0, min_value=0.1, max_value=5.0, step=0.1)
        spacing_y = st.number_input("Δy In-Plane (mm)", value=1.0, min_value=0.1, max_value=5.0, step=0.1)
    with col_s2:
        slice_z = st.number_input("Δz Thickness (mm)", value=3.0, min_value=0.5, max_value=10.0, step=0.5)
        triage_thresh = st.slider("Triage Gate (τ)", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
    
    st.markdown("---")
    st.subheader("📑 Project Documents")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        if Path("synopsis.html").is_file():
            st.markdown(f"[📄 View Synopsis](file://{Path('synopsis.html').resolve()})", unsafe_allow_html=True)
    with col_d2:
        if Path("presentation_slides.html").is_file():
            st.markdown(f"[📊 View Slides](file://{Path('presentation_slides.html').resolve()})", unsafe_allow_html=True)


# ==========================================
# Main Header Banner
# ==========================================
st.markdown("""
<div class="vtu-banner">
    <div class="inst-name">B.V.V. Sangha’s Biluru Gurubasava Mahaswamiji Institute of Technology, Mudhol (VTU Belagavi)</div>
    <div class="dept-name">Department of Artificial Intelligence and Machine Learning &nbsp;|&nbsp; Mini Project Workstation</div>
    <div class="project-header-title">AI-Assisted Multistage Brain MRI Analysis Using Deep Learning for Tumor Detection, Segmentation, Quantification and Explainable Visualization</div>
    <div style="margin-top: 8px;">
        <span class="stage-badge badge-stage1">Stage 1: Preprocessing</span>
        <span class="stage-badge badge-stage2">Stage 2: Detection</span>
        <span class="stage-badge badge-stage3">Stage 3: Segmentation</span>
        <span class="stage-badge badge-stage4">Stage 4: Volumetry</span>
        <span class="stage-badge badge-stage5">Stage 5: Grad-CAM</span>
    </div>
</div>
""", unsafe_allow_html=True)


# Tabs for full synopsis alignment
tab_analysis, tab_flowchart, tab_synopsis = st.tabs([
    "🔬 Diagnostic Workstation (Stages 1–6)",
    "📐 Figure 3.1: System Flowchart",
    "📑 Project Synopsis & Literature Survey"
])


def b64_to_cv2(b64_str: str) -> np.ndarray:
    """Decode base64 data URI to RGB numpy array."""
    if "," in b64_str:
        b64_str = b64_str.split(",")[1]
    raw_data = base64.b64decode(b64_str)
    nparr = np.frombuffer(raw_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


with tab_analysis:
    # ------------------------------------------------------------------
    # Scan Selection: 1-Click Clinical Presets + Local Upload
    # ------------------------------------------------------------------
    st.markdown("### Step 1: Ingest Brain MRI Scan")
    
    col_presets, col_upload = st.columns([1.2, 1])
    
    selected_image_bytes = None
    selected_filename = None
    
    samples_data = get_sample_scans().get("samples", [])
    
    with col_presets:
        st.markdown("**1-Click Clinical Benchmark Samples:**")
        p_cols = st.columns(len(samples_data)) if samples_data else [st.container()]
        for idx, sample in enumerate(samples_data):
            with p_cols[idx]:
                cat_label = sample.get("category", "Scan")
                btn_name = f"🔬 {cat_label}"
                if st.button(btn_name, key=f"btn_sample_{idx}", use_container_width=True):
                    sample_path = Path(sample["path"])
                    if sample_path.is_file():
                        selected_image_bytes = sample_path.read_bytes()
                        selected_filename = sample["filename"]
                        st.session_state["active_bytes"] = selected_image_bytes
                        st.session_state["active_filename"] = selected_filename
    
    with col_upload:
        st.markdown("**Or Upload Local MRI Scan (.png, .jpg, .nii):**")
        uploaded_file = st.file_uploader(
            "Upload Scan",
            type=["png", "jpg", "jpeg", "nii", "gz"],
            label_visibility="collapsed"
        )
        if uploaded_file is not None:
            selected_image_bytes = uploaded_file.read()
            selected_filename = uploaded_file.name
            st.session_state["active_bytes"] = selected_image_bytes
            st.session_state["active_filename"] = selected_filename

    # Retrieve current active scan from session state
    active_bytes = st.session_state.get("active_bytes", None)
    active_filename = st.session_state.get("active_filename", None)

    # ------------------------------------------------------------------
    # Execute Pipeline
    # ------------------------------------------------------------------
    if active_bytes is not None:
        st.markdown("---")
        with st.spinner("Executing 6-Stage Deep Learning Pipeline (Triage → Segmentation → Volumetry → Grad-CAM)..."):
            try:
                result = run_full_pipeline(
                    image_bytes=active_bytes,
                    filename=active_filename,
                    sx=spacing_x,
                    sy=spacing_y,
                    sz=slice_z,
                    do_skull_strip=do_skull_strip,
                    triage_threshold=triage_thresh,
                )
            except Exception as e:
                st.error(f"Error during execution: {e}")
                st.stop()

        # Stage 1 Quality Gate Check
        if not result.get("is_valid_mri", True):
            st.error(f"⚠️ **Stage 1 Quality Check Rejection:** {result.get('quality_check_error', 'Invalid Brain MRI')}")
            st.warning(
                "🛡️ **Clinical Guardrail Activated:** The uploaded file was rejected because it does not match "
                "the radiological characteristics of an authentic cranial Brain MRI scan slice. "
                "Random photos, desktop screenshots, and non-radiological graphics are blocked to prevent false tumor alerts. "
                "Please upload an authentic cranial MRI slice or click one of the clinical benchmark presets above."
            )
            raw_rgb = b64_to_cv2(result["images"]["raw_scan"])
            st.image(raw_rgb, caption=f"Rejected File Preview: {active_filename}", width=320)
            st.stop()

        triage = result["triage"]
        vol = result["volumetry"]
        images = result["images"]
        classification = result.get("classification")

        is_tumor = triage["is_tumor_present"]
        prob_pct = triage["confidence_percent"]

        # Decode visualization images
        raw_rgb = b64_to_cv2(images["raw_scan"])
        gradcam_rgb = b64_to_cv2(images["gradcam_heatmap"])
        mask_rgb = b64_to_cv2(images["segmentation_mask"])
        overlay_rgb = b64_to_cv2(images["segmentation_overlay"])

        # ------------------------------------------------------------------
        # Top Diagnostic Metric Cards (Stages 2 & 4)
        # ------------------------------------------------------------------
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        
        with col_m1:
            verdict_class = "val-positive" if is_tumor else "val-negative"
            verdict_text = "TUMOR POSITIVE" if is_tumor else "NO TUMOR (HEALTHY)"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Stage 2: Triage Verdict</div>
                <div class="metric-val {verdict_class}">{verdict_text}</div>
                <div style="font-size:0.8rem; color:#94a3b8;">ResNet-18 Screening Classifier</div>
            </div>
            """, unsafe_allow_html=True)

        with col_m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Stage 2: Confidence</div>
                <div class="metric-val val-cyan">{prob_pct:.1f}%</div>
                <div style="font-size:0.8rem; color:#94a3b8;">Posterior Sigmoid Probability</div>
            </div>
            """, unsafe_allow_html=True)

        with col_m3:
            tumor_vol = vol.get("tumor_volume_cm3", 0.0)
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Stage 4: Tumor Volume</div>
                <div class="metric-val val-amber">{tumor_vol:.3f} cm³</div>
                <div style="font-size:0.8rem; color:#94a3b8;">V = N_voxels × (Δx·Δy·Δz)</div>
            </div>
            """, unsafe_allow_html=True)

        with col_m4:
            subtype_str = classification.get("predicted_subtype", "N/A") if classification else "N/A"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Histological Subtype</div>
                <div class="metric-val" style="color:#c084fc;">{subtype_str}</div>
                <div style="font-size:0.8rem; color:#94a3b8;">Multi-Class Categorization</div>
            </div>
            """, unsafe_allow_html=True)

        # ------------------------------------------------------------------
        # Stage 6: Multi-Viewport Synchronized Clinical Report
        # ------------------------------------------------------------------
        st.markdown("### Step 2: Multi-Viewport Diagnostic Workstation (Stages 1–5)")
        
        vp1, vp2, vp3, vp4 = st.columns(4)
        with vp1:
            st.image(raw_rgb, caption="1. Ingested Brain MRI", use_container_width=True)
            st.markdown(f"<span style='font-size:0.8rem; color:#94a3b8;'>Scan: {active_filename}</span>", unsafe_allow_html=True)
            
        with vp2:
            st.image(gradcam_rgb, caption="2. Stage 5: Grad-CAM Saliency", use_container_width=True)
            st.markdown("<span style='font-size:0.8rem; color:#94a3b8;'>CNN Feature Attention Map</span>", unsafe_allow_html=True)

        with vp3:
            st.image(mask_rgb, caption="3. Stage 3: U-Net Lesion Mask", use_container_width=True)
            st.markdown(f"<span style='font-size:0.8rem; color:#94a3b8;'>Pixels: {vol.get('pixel_count', 0)} px</span>", unsafe_allow_html=True)

        with vp4:
            st.image(overlay_rgb, caption="4. Stage 4: Quantified Lesion", use_container_width=True)
            st.markdown(f"<span style='font-size:0.8rem; color:#94a3b8;'>Area: {vol.get('surface_area_cm2', 0.0):.2f} cm²</span>", unsafe_allow_html=True)

        # ------------------------------------------------------------------
        # Quantitative Clinical Parameter Table
        # ------------------------------------------------------------------
        st.markdown("### Step 3: Verified Morphometric Parameter Table")
        param_table = [
            {"Parameter": "Patient / Analysis Run ID", "Value": str(result["analysis_id"]), "Standard / Unit": "UUID Tracking"},
            {"Parameter": "Stage 2 Screening Triage", "Value": triage["decision"], "Standard / Unit": "ResNet-18 Triage Gate"},
            {"Parameter": "Posterior Tumor Probability", "Value": f"{prob_pct:.2f}%", "Standard / Unit": "Calibrated Sigmoid"},
            {"Parameter": "Pathological Subtype", "Value": subtype_str, "Standard / Unit": "Glioma / Meningioma / Pituitary / Healthy"},
            {"Parameter": "Lesion Foreground Pixels", "Value": f"{vol.get('pixel_count', 0)} px", "Standard / Unit": "U-Net Binary Segmentation"},
            {"Parameter": "In-Plane Cross Sectional Area", "Value": f"{vol.get('surface_area_cm2', 0.0):.3f} cm²", "Standard / Unit": "A = N_px × (Δx × Δy) / 100"},
            {"Parameter": "Total Estimated Tumor Volume", "Value": f"{tumor_vol:.4f} cm³", "Standard / Unit": "V = N_px × (Δx × Δy × Δz) / 1000"},
            {"Parameter": "Spatial Centroid Coordinates", "Value": str(vol.get("centroid", "N/A")), "Standard / Unit": "(Cx, Cy) Image Moments"},
            {"Parameter": "Max Feret Caliper Dimension", "Value": f"{vol.get('max_diameter_mm', 0.0):.2f} mm" if vol.get('max_diameter_mm') else "0.0 mm", "Standard / Unit": "Max Diagonal Extent"},
        ]
        st.table(param_table)

    else:
        st.info("👆 Please select one of the clinical benchmark samples above or upload an MRI scan to begin the multistage analysis.")


# ==========================================
# Tab 2: System Flowchart (Figure 3.1)
# ==========================================
with tab_flowchart:
    st.subheader("Figure 3.1: Flowchart of the Proposed Brain Tumor Detection and Segmentation System")
    svg_path = config.OUTPUT_DIR / "system_flowchart.svg"
    if svg_path.is_file():
        svg_content = svg_path.read_text(encoding="utf-8")
        st.image(svg_content, use_container_width=True)
    else:
        st.warning("SVG flowchart file not found at outputs/system_flowchart.svg.")

    st.markdown("""
    **Architectural Dataflow Summary:**
    1. **Data Ingestion & Preprocessing:** Raw brain scans undergo Otsu skull-stripping (brain mask extraction), spatial resampling to $256 \\times 256$, and foreground Z-score intensity normalization.
    2. **Stage 1 (Detection & Triage):** Deep ResNet-18 triage classifier evaluates scan for tumor presence ($P \\ge 0.50$). If normal, report is issued immediately; if suspicious, scan cascades to segmentation.
    3. **Stage 2 (Precision Segmentation):** 2D U-Net with skip connections produces a pixel-level binary lesion mask.
    4. **Stage 3 (Volumetric Quantification):** Computes physical tumor volume ($cm^3$), cross-sectional area ($cm^2$), centroid, and max diameter using spatial voxel spacing.
    5. **Stage 4 (Explainable AI):** Grad-CAM extracts feature gradients at the final conv layer to construct attention heatmaps overlaid on the anatomical scan.
    6. **Stage 5 (Clinical Deployment):** Unified FastAPI backend microservice serving dual workstations (Streamlit + Glassmorphic Web App).
    """)


# ==========================================
# Tab 3: Synopsis & Literature Survey
# ==========================================
with tab_synopsis:
    st.subheader("1. Literature Survey")
    lit_data = [
        {"Sl.": 1, "Author(s) & Year": "Pereira et al. (2016)", "Methodology": "Convolutional Neural Network (CNN)", "Description": "Proposed a CNN-based method for brain tumor segmentation using MRI images and intensity data augmentation."},
        {"Sl.": 2, "Author(s) & Year": "Ronneberger et al. (2015)", "Methodology": "U-Net Architecture", "Description": "Introduced U-Net for biomedical image segmentation using encoder-decoder structure and skip connections to locate tumor regions."},
        {"Sl.": 3, "Author(s) & Year": "Havaei et al. (2017)", "Methodology": "Deep Neural Network (DNN)", "Description": "Developed a deep-learning model combining local and global image features to improve brain tumor segmentation."},
        {"Sl.": 4, "Author(s) & Year": "Kamnitsas et al. (2017)", "Methodology": "3D CNN & CRF", "Description": "Proposed a multi-scale 3D CNN combined with a Conditional Random Field to improve lesion segmentation using spatial and contextual information."},
        {"Sl.": 5, "Author(s) & Year": "Işın et al. (2016)", "Methodology": "Deep-Learning Review", "Description": "Reviewed deep-learning techniques for brain tumor analysis and discussed limitations and inter-rater variability of manual segmentation."},
        {"Sl.": 6, "Author(s) & Year": "Isensee et al. (2021)", "Methodology": "nnU-Net Framework", "Description": "Introduced an automated framework that adapts preprocessing, network configuration, and training strategies dynamically."},
        {"Sl.": 7, "Author(s) & Year": "Selvaraju et al. (2017)", "Methodology": "Grad-CAM", "Description": "Introduced visual explanations for CNN predictions via gradient tracking, helping explain brain tumor classification results."},
        {"Sl.": 8, "Author(s) & Year": "Menze et al. (2015)", "Methodology": "BRATS Benchmark", "Description": "Presented a comprehensive multimodal study of brain tumor analysis and established a standardized benchmark for evaluating automated segmentation methods."},
    ]
    st.table(lit_data)

    st.markdown("""
    ### 1.1 Overall Summary
    The literature survey shows that deep-learning techniques, particularly CNN and U-Net architectures, are widely used for brain tumor detection and segmentation. Automated frameworks such as nnU-Net improve segmentation workflows, while Grad-CAM helps visualize the regions influencing model predictions. These studies provide a foundation for developing an automated brain tumor detection and segmentation system using MRI images.

    ### 1.2 Research Gap
    Many existing systems concentrate on only one task such as tumor classification or segmentation. The proposed project aims to combine preprocessing, tumor detection, precise segmentation, tumor volume calculation and explainable visualization into a single multistage workflow with a user-friendly dashboard.

    ### 2. Objectives
    - **Main Objective:** To develop an AI-assisted multistage brain MRI analysis system that can automatically detect brain tumors, segment tumor regions, estimate tumor volume and provide explainable visualizations using deep learning.
    - **Specific Objectives:**
      1. Preprocess brain MRI images using skull stripping, resizing and Z-score normalization.
      2. Develop a CNN-based model for tumor detection and classification.
      3. Use a U-Net-based model for precise tumor segmentation.
      4. Calculate tumor volume from the segmented tumor region in $cm^3$.
      5. Generate Grad-CAM heatmaps for visual explanation of CNN predictions.
      6. Integrate the complete pipeline into a dashboard using FastAPI with Streamlit/React.
      7. Evaluate the system using suitable classification, segmentation, and quantitative metrics.
    """)
