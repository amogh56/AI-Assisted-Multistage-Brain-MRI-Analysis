"""
Generate NeuroVision AI Mini-Project Presentation (.pptx) with crisp Hospital Light
visual styling and high-resolution Use Case, Flow, and ER diagrams.
"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Circle, Polygon

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE


BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PPTX_PATH = BASE_DIR / "NeuroVision_AI_Presentation.pptx"

# Hospital Light Palette
C_BG = RGBColor(0xF4, 0xF7, 0xFA)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_TEAL = RGBColor(0x0E, 0x74, 0x90)
C_TEAL_DARK = RGBColor(0x15, 0x5E, 0x75)
C_TEAL_SOFT = RGBColor(0xE6, 0xF4, 0xF7)
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)
C_SLATE = RGBColor(0x47, 0x55, 0x69)
C_BORDER = RGBColor(0xD2, 0xE0, 0xEC)
C_CRIMSON = RGBColor(0xBE, 0x12, 0x3C)
C_CRIMSON_SOFT = RGBColor(0xFF, 0xF1, 0xF2)
C_GREEN = RGBColor(0x04, 0x78, 0x57)
C_GREEN_SOFT = RGBColor(0xEC, 0xFD, 0xF5)
C_INDIGO = RGBColor(0x3B, 0x59, 0x98)


# ==============================================================================
# 1. Diagram Generators (Matplotlib -> 300 DPI PNG)
# ==============================================================================
def _box(ax, x, y, w, h, text, fc="#ffffff", ec="#0e7490", tc="#0f172a", fs=10, bold=True, lw=1.8):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", color="#0e7490", lx=None, ly=None):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.55", color=color, lw=1.7),
        zorder=2
    )
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=8.5,
                fontweight="bold", color="#155e75",
                bbox=dict(boxstyle="round,pad=0.18", fc="#f4f7fa", ec="none"), zorder=5)


def _draw_actor(ax, x, y, label):
    # Stick figure for UML Use Case diagram
    head = Circle((x, y + 0.06), 0.028, fc="#e6f4f7", ec="#0e7490", lw=2, zorder=4)
    ax.add_patch(head)
    ax.plot([x, x], [y + 0.032, y - 0.035], color="#0e7490", lw=2, zorder=4)
    ax.plot([x - 0.035, x + 0.035], [y + 0.008, y + 0.008], color="#0e7490", lw=2, zorder=4)
    ax.plot([x, x - 0.028], [y - 0.035, y - 0.085], color="#0e7490", lw=2, zorder=4)
    ax.plot([x, x + 0.028], [y - 0.035, y - 0.085], color="#0e7490", lw=2, zorder=4)
    ax.text(x, y - 0.125, label, ha="center", va="top", fontsize=9.5, fontweight="bold", color="#0f172a")


def generate_use_case_diagram(path: Path):
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=280)
    fig.patch.set_facecolor("#ffffff")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # System Boundary
    boundary = FancyBboxPatch(
        (0.22, 0.06), 0.56, 0.88,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#f4f7fa", edgecolor="#0e7490", linewidth=2, zorder=1
    )
    ax.add_patch(boundary)
    ax.text(0.50, 0.905, "NeuroVision AI System Boundary", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#0e7490")

    use_cases = [
        (0.50, 0.80, "Register / Sign In (Auth Session)"),
        (0.50, 0.69, "Upload Brain MRI / Choose Benchmark"),
        (0.50, 0.58, "Stage 1 MRI Quality Validation & Skull Strip"),
        (0.50, 0.47, "Tumor Triage & 4-Class Subtyping"),
        (0.50, 0.36, "U-Net Lesion Segmentation & cm³ Volumetry"),
        (0.50, 0.25, "Grad-CAM Heatmap & 3D Brain Explorer"),
        (0.50, 0.14, "Account Scan History & PDF / JSON Export"),
    ]
    for ux, uy, label in use_cases:
        ov = Ellipse((ux, uy), 0.44, 0.078, fc="#ffffff", ec="#155e75", lw=1.6, zorder=3)
        ax.add_patch(ov)
        ax.text(ux, uy, label, ha="center", va="center", fontsize=9, fontweight="bold", color="#0f172a", zorder=4)

    # Actors
    _draw_actor(ax, 0.10, 0.55, "Clinician /\nResearcher")
    _draw_actor(ax, 0.90, 0.72, "Auth & SQLite\nSession DB")
    _draw_actor(ax, 0.90, 0.33, "PyTorch AI\nPipeline")

    # Associations Left Actor
    for _, uy, _ in use_cases:
        ax.plot([0.145, 0.28], [0.54, uy], color="#475569", lw=1.2, zorder=2)

    # Associations Right Actors
    for uy in [0.80, 0.14]:
        ax.plot([0.72, 0.855], [uy, 0.71], color="#0e7490", lw=1.3, ls="--", zorder=2)
    for uy in [0.58, 0.47, 0.36, 0.25]:
        ax.plot([0.72, 0.855], [uy, 0.34], color="#0e7490", lw=1.3, ls="--", zorder=2)

    plt.tight_layout(pad=0.2)
    plt.savefig(path, dpi=280, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def generate_flow_diagram(path: Path):
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=280)
    fig.patch.set_facecolor("#ffffff")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, 0.12, 0.86, 0.19, 0.11, "User Login / Register\n(/login + nv_session)", fc="#e6f4f7")
    _box(ax, 0.37, 0.86, 0.20, 0.11, "MRI Ingestion\n(Upload / Sample Preset)")
    _box(ax, 0.63, 0.86, 0.20, 0.11, "Stage 1 Quality Gate\n(validate_brain_mri)", fc="#eef6f8")
    _box(ax, 0.89, 0.86, 0.16, 0.11, "Reject Non-MRI\n(Guardrail Alert)", fc="#fff1f2", ec="#be123c", tc="#be123c")

    _box(ax, 0.63, 0.60, 0.21, 0.11, "Preprocess & Normalize\n(Otsu + 256×256 Z-Score)")
    _box(ax, 0.37, 0.60, 0.20, 0.11, "Stage 2: ResNet-18\nBinary Triage + 4-Class", fc="#e6f4f7")
    _box(ax, 0.12, 0.60, 0.19, 0.11, "Stage 5: Grad-CAM\n(Layer4 Saliency Map)")

    _box(ax, 0.37, 0.33, 0.20, 0.11, "Stage 3: 2D U-Net\nTumor Mask (if positive)")
    _box(ax, 0.63, 0.33, 0.21, 0.11, "Stage 4: Volumetry\n(cm³, cm², Diameter, Centroid)")

    _box(ax, 0.38, 0.10, 0.56, 0.11, "Stage 6: Save User SQLite scan_runs → Dashboard, 3D Viewer & PDF Report",
         fc="#0e7490", ec="#0e7490", tc="#ffffff")

    _arrow(ax, 0.23, 0.86, 0.255, 0.86)
    _arrow(ax, 0.485, 0.86, 0.515, 0.86)
    _arrow(ax, 0.745, 0.86, 0.795, 0.86, label="Invalid", color="#be123c", lx=0.77, ly=0.925)
    _arrow(ax, 0.63, 0.79, 0.63, 0.67, label="Valid MRI", lx=0.695, ly=0.73)
    _arrow(ax, 0.51, 0.60, 0.485, 0.60)
    _arrow(ax, 0.255, 0.60, 0.23, 0.60)
    _arrow(ax, 0.37, 0.53, 0.37, 0.40, label="Tumor+", lx=0.425, ly=0.465)
    _arrow(ax, 0.485, 0.33, 0.51, 0.33)
    _arrow(ax, 0.12, 0.53, 0.23, 0.17)
    _arrow(ax, 0.37, 0.26, 0.37, 0.17)
    _arrow(ax, 0.63, 0.26, 0.51, 0.17)

    plt.tight_layout(pad=0.2)
    plt.savefig(path, dpi=280, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def generate_er_diagram(path: Path):
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=280)
    fig.patch.set_facecolor("#ffffff")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def draw_table(x, y, w, h, header, fields):
        # Outer card
        outer = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.015",
                               fc="#ffffff", ec="#0e7490", lw=1.8, zorder=2)
        ax.add_patch(outer)
        hh = 0.085
        hdr = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.005,rounding_size=0.012",
                             fc="#0e7490", ec="#0e7490", lw=1, zorder=3)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hh / 2, header, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#ffffff", zorder=4)
        step = (h - hh - 0.02) / len(fields)
        for idx, line in enumerate(fields):
            ty = y + h - hh - 0.025 - idx * step
            is_key = line.startswith("PK") or line.startswith("FK")
            ax.text(x + 0.02, ty, line, ha="left", va="top", fontsize=8.7,
                    fontweight="bold" if is_key else "normal",
                    color="#155e75" if is_key else "#0f172a", zorder=4)

    draw_table(
        0.04, 0.30, 0.26, 0.50,
        "USERS",
        [
            "PK  id (INTEGER)",
            "    username (TEXT, UNIQUE)",
            "    username_lower (UNIQUE)",
            "    email (TEXT, UNIQUE)",
            "    salt (TEXT)",
            "    password_hash (PBKDF2)",
            "    created_at (ISO TEXT)",
        ]
    )

    draw_table(
        0.37, 0.57, 0.27, 0.34,
        "SESSIONS",
        [
            "PK  token (TEXT)",
            "FK  user_id -> users.id",
            "    created_at (ISO TEXT)",
            "    expires_at (7-day TTL)",
        ]
    )

    draw_table(
        0.37, 0.06, 0.31, 0.45,
        "SCAN_RUNS",
        [
            "PK  analysis_id (TEXT)",
            "PK/FK user_id -> users.id",
            "    created_at, filename",
            "    is_valid_mri, is_tumor",
            "    predicted_subtype",
            "    confidence_percent, volume_cm3",
            "    result_json (Full Payload)",
        ]
    )

    draw_table(
        0.74, 0.28, 0.23, 0.42,
        "AI_ARTIFACTS (Files)",
        [
            "FK  run_id -> analysis_id",
            "    raw.png (MRI Slice)",
            "    mask.png (U-Net Mask)",
            "    seg_overlay.png",
            "    gradcam_overlay.png",
        ]
    )

    # Relationships with cardinality labels placed cleanly in whitespace
    ax.plot([0.305, 0.365], [0.68, 0.74], color="#0e7490", lw=2)
    ax.text(0.312, 0.725, "1", fontsize=9.5, fontweight="bold", color="#0e7490", bbox=dict(fc="#ffffff", ec="none", pad=1))
    ax.text(0.345, 0.765, "N", fontsize=9.5, fontweight="bold", color="#0e7490", bbox=dict(fc="#ffffff", ec="none", pad=1))

    ax.plot([0.305, 0.365], [0.42, 0.31], color="#0e7490", lw=2)
    ax.text(0.312, 0.44, "1", fontsize=9.5, fontweight="bold", color="#0e7490", bbox=dict(fc="#ffffff", ec="none", pad=1))
    ax.text(0.345, 0.28, "N", fontsize=9.5, fontweight="bold", color="#0e7490", bbox=dict(fc="#ffffff", ec="none", pad=1))

    ax.plot([0.685, 0.735], [0.34, 0.46], color="#475569", lw=1.8, ls="--")
    ax.text(0.688, 0.385, "1", fontsize=9.5, fontweight="bold", color="#475569", bbox=dict(fc="#ffffff", ec="none", pad=1))
    ax.text(0.710, 0.485, "1..4", fontsize=9.5, fontweight="bold", color="#475569", bbox=dict(fc="#ffffff", ec="none", pad=1))

    ax.text(0.50, 0.96, "SQLite Relational Schema (outputs/neurovision.db) — Per-User Data Isolation",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#0f172a")

    plt.tight_layout(pad=0.2)
    plt.savefig(path, dpi=280, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


# ==============================================================================
# 2. PowerPoint Slide Helpers
# ==============================================================================
def set_slide_bg(slide, color=C_BG):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, num_str, title_str, subtitle_str=""):
    # Top accent strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    strip.fill.solid()
    strip.fill.fore_color.rgb = C_TEAL
    strip.line.fill.background()

    # Pill badge
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(0.28), Inches(0.95), Inches(0.36))
    badge.fill.solid()
    badge.fill.fore_color.rgb = C_TEAL_SOFT
    badge.line.color.rgb = C_TEAL
    tf_b = badge.text_frame
    tf_b.margin_left = tf_b.margin_right = tf_b.margin_top = tf_b.margin_bottom = 0
    p_b = tf_b.paragraphs[0]
    p_b.alignment = PP_ALIGN.CENTER
    r_b = p_b.add_run()
    r_b.text = num_str
    r_b.font.name = "Calibri"
    r_b.font.size = Pt(12)
    r_b.font.bold = True
    r_b.font.color.rgb = C_TEAL_DARK

    # Title box
    tbox = slide.shapes.add_textbox(Inches(1.68), Inches(0.20), Inches(10.8), Inches(0.65))
    tf = tbox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title_str
    r.font.name = "Calibri"
    r.font.size = Pt(26)
    r.font.bold = True
    r.font.color.rgb = C_NAVY

    if subtitle_str:
        sbox = slide.shapes.add_textbox(Inches(0.6), Inches(0.75), Inches(12.1), Inches(0.35))
        stf = sbox.text_frame
        stf.word_wrap = True
        sp = stf.paragraphs[0]
        sr = sp.add_run()
        sr.text = subtitle_str
        sr.font.name = "Calibri"
        sr.font.size = Pt(13)
        sr.font.color.rgb = C_SLATE

    # Footer
    fbox = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(12.1), Inches(0.3))
    ftf = fbox.text_frame
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = "NeuroVision AI · Dept. of AI & ML · B.V.V. Sangha's BGMIT, Mudhol (VTU Belagavi)"
    fr.font.name = "Calibri"
    fr.font.size = Pt(10.5)
    fr.font.color.rgb = C_SLATE


def add_card(slide, x, y, w, h, title=None, bullets=None, fc=C_WHITE, ec=C_BORDER, title_color=C_TEAL_DARK, body_size=14.5):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = fc
    card.line.color.rgb = ec
    card.line.width = Pt(1.2)

    tb = slide.shapes.add_textbox(Inches(x + 0.25), Inches(y + 0.18), Inches(w - 0.5), Inches(h - 0.34))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True

    if title:
        p = tf.paragraphs[0]
        first = False
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = title
        r.font.name = "Calibri"
        r.font.size = Pt(17)
        r.font.bold = True
        r.font.color.rgb = title_color

    if bullets:
        for item in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = Pt(7)
            p.line_spacing = 1.2
            if isinstance(item, tuple):
                lead, rest = item
                r1 = p.add_run()
                r1.text = "• " + lead + " "
                r1.font.name = "Calibri"
                r1.font.size = Pt(body_size)
                r1.font.bold = True
                r1.font.color.rgb = C_NAVY
                r2 = p.add_run()
                r2.text = rest
                r2.font.name = "Calibri"
                r2.font.size = Pt(body_size)
                r2.font.color.rgb = C_SLATE
            else:
                r = p.add_run()
                r.text = "• " + item
                r.font.name = "Calibri"
                r.font.size = Pt(body_size)
                r.font.color.rgb = C_NAVY
    return card


def build_presentation():
    usecase_img = OUT_DIR / "ppt_usecase.png"
    flow_img = OUT_DIR / "ppt_flow.png"
    er_img = OUT_DIR / "ppt_er.png"

    generate_use_case_diagram(usecase_img)
    generate_flow_diagram(flow_img)
    generate_er_diagram(er_img)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # Title Slide
    # ------------------------------------------------------------------
    s0 = prs.slides.add_slide(blank)
    set_slide_bg(s0, C_BG)

    left_bar = s0.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.32), Inches(7.5))
    left_bar.fill.solid()
    left_bar.fill.fore_color.rgb = C_TEAL
    left_bar.line.fill.background()

    inst_box = s0.shapes.add_textbox(Inches(0.9), Inches(0.75), Inches(11.5), Inches(0.9))
    itf = inst_box.text_frame
    p = itf.paragraphs[0]
    r = p.add_run()
    r.text = "B.V.V. SANGHA’S BILURU GURUBASAVA MAHASWAMIJI INSTITUTE OF TECHNOLOGY, MUDHOL (VTU BELAGAVI)"
    r.font.name = "Calibri"
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = C_TEAL
    p2 = itf.add_paragraph()
    r2 = p2.add_run()
    r2.text = "Department of Artificial Intelligence and Machine Learning  |  Mini-Project Presentation"
    r2.font.name = "Calibri"
    r2.font.size = Pt(14)
    r2.font.color.rgb = C_SLATE

    title_box = s0.shapes.add_textbox(Inches(0.9), Inches(1.85), Inches(11.6), Inches(2.2))
    ttf = title_box.text_frame
    ttf.word_wrap = True
    tp = ttf.paragraphs[0]
    tp.line_spacing = 1.15
    tr = tp.add_run()
    tr.text = "AI-Assisted Multistage Brain MRI Analysis Using Deep Learning for Tumor Detection, Segmentation, Quantification & Explainable Visualization"
    tr.font.name = "Calibri"
    tr.font.size = Pt(31)
    tr.font.bold = True
    tr.font.color.rgb = C_NAVY

    sub_p = ttf.add_paragraph()
    sub_p.space_before = Pt(14)
    sub_r = sub_p.add_run()
    sub_r.text = "NeuroVision AI — End-to-End Authenticated Clinical Research Workstation"
    sub_r.font.name = "Calibri"
    sub_r.font.size = Pt(18)
    sub_r.font.bold = True
    sub_r.font.color.rgb = C_TEAL_DARK

    add_card(
        s0, 0.9, 4.65, 11.6, 2.05,
        title="Project Team",
        bullets=[
            ("Bhagyashree Ninganoor", "(2LB24AI010) — Team Leader"),
            ("Rakshita Patil", "(2LB24AI029) — Team Member"),
            ("Amogh Yalameli", "(2LB24AI003) — Team Member"),
            ("Karthik Beerannavar", "(2LB24AI017) — Team Member"),
        ],
        body_size=14.5
    )

    # ------------------------------------------------------------------
    # Slide 1: Introduction
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1)
    add_header(s1, "SLIDE 01", "1. Introduction", "Clinical context and motivation for multistage deep learning in neuro-oncology")
    add_card(
        s1, 0.6, 1.35, 6.0, 5.45,
        title="Clinical Context",
        bullets=[
            ("High-Impact Disease:", "Primary brain tumors (Glioma, Meningioma, Pituitary Adenoma) require rapid, accurate MRI diagnosis for surgical and radiotherapy planning."),
            ("Magnetic Resonance Imaging:", "MRI provides superior soft-tissue contrast without ionizing radiation, serving as the gold standard for cranial evaluation."),
            ("Manual Bottleneck:", "Radiologists inspect hundreds of axial slices per study, making manual lesion tracing tedious and prone to fatigue."),
            ("Decision Support Need:", "AI systems must go beyond binary labels to localize margins, measure real physical volume (cm³), and justify findings visually."),
        ]
    )
    add_card(
        s1, 6.85, 1.35, 5.88, 5.45,
        title="NeuroVision AI Solution Overview",
        bullets=[
            ("Stage 1 — Quality Gate & Preprocessing:", "Rejects non-MRI inputs automatically; applies Otsu skull-stripping and Z-score normalization."),
            ("Stage 2 — Triage & 4-Class Subtyping:", "ResNet-18 screening (100% recall) paired with Glioma / Meningioma / Pituitary / Healthy classification."),
            ("Stage 3 & 4 — U-Net & Volumetry:", "2D U-Net delineates lesion boundaries and computes physical volume (cm³), area (cm²), and caliper diameter."),
            ("Stage 5 & 6 — XAI & Workstation:", "Grad-CAM Layer4 heatmaps, rotatable 3D brain explorer, and SQLite-authenticated multi-user web dashboards."),
        ],
        fc=C_WHITE
    )

    # ------------------------------------------------------------------
    # Slide 2: Problem Statement
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header(s2, "SLIDE 02", "2. Problem Statement", "Addressing diagnostic delays, black-box predictions, and lack of quantitative outputs")
    add_card(
        s2, 0.6, 1.35, 12.13, 2.05,
        title="Core Problem Statement",
        bullets=[
            "Conventional MRI workflows suffer from slow manual delineation (>15% inter-observer variability) and high false-negative risk under clinical workload.",
            "Existing automated tools often act as 'black boxes'—outputting a single class label without spatial segmentation, physical cm³ tumor volume, radiological input guardrails, or user-isolated reporting.",
        ],
        fc=C_TEAL_SOFT, ec=C_TEAL, body_size=15
    )
    add_card(
        s2, 0.6, 3.65, 5.9, 3.15,
        title="Key Challenges Addressed",
        bullets=[
            ("False Negatives:", "Missed lesions during rapid triage delay urgent treatment."),
            ("Dimensionless Counts:", "Raw pixel counts fail to reflect real physical tumor burden."),
            ("Non-MRI Artifacts:", "Accidental non-radiological uploads can trigger false positives."),
            ("Trust & Security:", "Unexplained AI and shared unauthenticated dashboards cannot support clinical workflows."),
        ],
        body_size=13.5
    )
    add_card(
        s2, 6.8, 3.65, 5.93, 3.15,
        title="Engineering Targets",
        bullets=[
            ("100% Triage Recall:", "Zero false negatives on held-out screening benchmark."),
            ("Precise Segmentation:", "High-overlap 2D U-Net masks via Dice + BCE loss."),
            ("Physical Quantification:", "Automated cm³ volume from voxel spacing (Δx × Δy × Δz)."),
            ("End-to-End Stack:", "FastAPI + SQLite authentication with per-account scan history & PDF reports."),
        ],
        body_size=13.5
    )

    # ------------------------------------------------------------------
    # Slide 3: Abstract
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(s3, "SLIDE 03", "3. Abstract", "Unified summary of methodology, models, empirical results, and system deployment")
    add_card(
        s3, 0.6, 1.35, 12.13, 3.25,
        title="Project Abstract",
        bullets=[
            "NeuroVision AI presents an end-to-end, AI-assisted multistage brain MRI analysis system integrating tumor validation, detection, subtyping, segmentation, physical volumetry, and explainable visualization.",
            "Raw MRI slices undergo Stage 1 radiological quality gating, Otsu skull-stripping, resampling to 256×256, and Z-score normalization. A modified ResNet-18 binary classifier screens scans (99.54% accuracy, 100% recall), while a 4-class ResNet-18 distinguishes Glioma, Meningioma, Pituitary Tumor, and Healthy Controls (96.80% validation accuracy).",
            "For suspicious cases, a 2D U-Net segments tumor margins (0.799 Dice) and computes physical volume (cm³), surface area (cm²), centroid, and caliper diameter, paired with Grad-CAM Layer4 saliency heatmaps inside an authenticated FastAPI + SQLite web workstation."
        ],
        body_size=14.5
    )
    kpis = [
        ("99.54% / 100%", "Triage Accuracy & Recall", C_TEAL),
        ("96.80%", "4-Class Subtype Accuracy", C_INDIGO),
        ("0.799 Dice", "U-Net Mask Precision", C_GREEN),
        ("33 / 33 OK", "Automated E2E Tests", C_TEAL_DARK),
    ]
    for i, (val, lbl, col) in enumerate(kpis):
        kx = 0.6 + i * 3.1
        c = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(kx), Inches(4.85), Inches(2.85), Inches(1.85))
        c.fill.solid()
        c.fill.fore_color.rgb = C_WHITE
        c.line.color.rgb = col
        c.line.width = Pt(1.8)
        tb = s3.shapes.add_textbox(Inches(kx + 0.15), Inches(5.15), Inches(2.55), Inches(1.3))
        tf = tb.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        r1 = p1.add_run()
        r1.text = val
        r1.font.name = "Calibri"
        r1.font.size = Pt(24)
        r1.font.bold = True
        r1.font.color.rgb = col
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(8)
        r2 = p2.add_run()
        r2.text = lbl
        r2.font.name = "Calibri"
        r2.font.size = Pt(13)
        r2.font.color.rgb = C_SLATE

    # ------------------------------------------------------------------
    # Slide 4: Literature Survey
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header(s4, "SLIDE 04", "4. Literature Survey", "Foundational deep learning architectures, Grad-CAM explainability, and BraTS standards")

    rows = [
        ["Sl.", "Author(s) & Year", "Methodology", "Key Contribution"],
        ["1", "Pereira et al. (2016)", "CNN + Data Augmentation", "Small-kernel CNN patch features with intensity/spatial augmentation"],
        ["2", "Ronneberger et al. (2015)", "U-Net Architecture", "Symmetric encoder–decoder with skip connections for fine biomedical boundaries"],
        ["3", "Havaei et al. (2017)", "Two-Pathway Neural Net", "Combined local detail and wider spatial context for tumor tissue labeling"],
        ["4", "Kamnitsas et al. (2017)", "Multiscale 3D CNN + CRF", "Dual-pathway 3D CNN refined with conditional random fields"],
        ["5", "Işın et al. (2016)", "Literature Review", "Comprehensive survey of deep learning vs. manual MRI delineation challenges"],
        ["6", "Isensee et al. (2021)", "nnU-Net", "Self-configuring medical segmentation pipeline adapting to dataset fingerprints"],
        ["7", "Selvaraju et al. (2017)", "Grad-CAM", "Class-gradient weighted activation maps for visual CNN interpretability"],
        ["8", "Menze et al. (2015)", "BraTS Benchmark", "Standardized multimodal evaluation framework against expert masks"],
    ]
    tbl_shape = s4.shapes.add_table(len(rows), 4, Inches(0.6), Inches(1.25), Inches(12.13), Inches(5.55))
    tbl = tbl_shape.table
    widths = [Inches(0.65), Inches(2.45), Inches(2.95), Inches(6.08)]
    for idx, w in enumerate(widths):
        tbl.columns[idx].width = w

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = C_TEAL
            elif r_idx % 2 == 1:
                cell.fill.fore_color.rgb = C_WHITE
            else:
                cell.fill.fore_color.rgb = C_BG
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = val
            r.font.name = "Calibri"
            r.font.size = Pt(12.5 if r_idx == 0 else 11.5)
            r.font.bold = (r_idx == 0 or c_idx <= 1)
            r.font.color.rgb = C_WHITE if r_idx == 0 else C_NAVY

    # ------------------------------------------------------------------
    # Slide 5: Use Case Diagram
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(s5, "SLIDE 05", "5. Use Case Diagram", "Actors, authentication boundaries, AI inference tasks, and clinical reporting interactions")
    add_card(s5, 0.55, 1.25, 8.75, 5.65, fc=C_WHITE)
    s5.shapes.add_picture(str(usecase_img), Inches(0.68), Inches(1.38), width=Inches(8.48))
    add_card(
        s5, 9.5, 1.25, 3.25, 5.65,
        title="Actors & Interactions",
        bullets=[
            ("Clinician / Researcher:", "Authenticates, uploads MRIs, configures Δx/Δy/Δz spacing, explores 3D/Grad-CAM, downloads PDFs."),
            ("Auth & SQLite DB:", "Validates credentials, issues HttpOnly sessions, isolates per-user scan history."),
            ("PyTorch Engine:", "Executes MRI validation, ResNet-18 screening, U-Net masking, and Grad-CAM."),
        ],
        body_size=12.5
    )

    # ------------------------------------------------------------------
    # Slide 6: Flow Diagram
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(s6, "SLIDE 06", "6. Flow Diagram", "End-to-end processing pipeline from login and MRI gating to segmented volume reporting")
    add_card(s6, 0.55, 1.25, 12.23, 5.65, fc=C_WHITE)
    s6.shapes.add_picture(str(flow_img), Inches(0.85), Inches(1.35), width=Inches(11.6))

    # ------------------------------------------------------------------
    # Slide 7: ER Diagram
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(s7, "SLIDE 07", "7. ER Diagram", "Relational SQLite persistence model enabling multi-user security and scan isolation")
    add_card(s7, 0.55, 1.25, 12.23, 5.65, fc=C_WHITE)
    s7.shapes.add_picture(str(er_img), Inches(0.85), Inches(1.35), width=Inches(11.6))

    # ------------------------------------------------------------------
    # Slide 8: Hardware and Software Requirements
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(s8, "SLIDE 08", "8. Hardware and Software Requirements", "Recommended compute hardware and development/deployment software environment")
    add_card(
        s8, 0.6, 1.35, 5.9, 5.45,
        title="Hardware Requirements",
        bullets=[
            ("Processor (CPU):", "Multi-core x86_64 or Apple Silicon (M1/M2/M3/M4) processor."),
            ("GPU Acceleration:", "Apple Silicon MPS or NVIDIA CUDA GPU (minimum 6–8 GB VRAM for model training; CPU supported for inference)."),
            ("Memory (RAM):", "Minimum 8 GB RAM (16 GB recommended for multi-batch training on 9,215 MRI scans)."),
            ("Storage:", "10+ GB free SSD space for datasets, PyTorch checkpoints (.pth), and SQLite/PNG run artifacts."),
            ("Display & Network:", "1280×720+ display resolution; modern web browser (Chrome / Brave / Safari / Firefox)."),
        ],
        body_size=13.5
    )
    add_card(
        s8, 6.8, 1.35, 5.93, 5.45,
        title="Software Requirements",
        bullets=[
            ("Operating System:", "macOS (MPS enabled), Linux (Ubuntu 20.04+), or Windows 10/11."),
            ("Runtime Environment:", "Python 3.9+ with isolated Virtual Environment (venv)."),
            ("Deep Learning Stack:", "PyTorch, TorchVision, MONAI, Scikit-Learn, NumPy, SciPy."),
            ("Computer Vision & Imaging:", "OpenCV (cv2), Pillow (PIL), NiBabel (NIfTI headers), Matplotlib."),
            ("Web & Database Stack:", "FastAPI, Uvicorn, Pydantic, SQLite3 (`neurovision.db`), Streamlit, HTML5 / CSS3 / ES6 JavaScript."),
        ],
        body_size=13.5
    )

    # ------------------------------------------------------------------
    # Slide 9: Technologies Used
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header(s9, "SLIDE 09", "9. Technologies Used", "Core AI architectures, computer vision pipelines, and full-stack web technologies")
    tech_cards = [
        ("Deep Learning & XAI", [
            ("PyTorch & MONAI:", "ResNet-18 triage & 4-class training/inference"),
            ("2D U-Net:", "Skip-connected encoder–decoder segmentation"),
            ("Grad-CAM:", "Layer4 gradient saliency heatmaps"),
        ]),
        ("Medical Imaging & Math", [
            ("OpenCV & PIL:", "Otsu skull stripping, contours, bounding box"),
            ("NumPy:", "Foreground Z-score & cm³ voxel volumetry"),
            ("Stage 1 Validator:", "Non-MRI radiological safety gate"),
        ]),
        ("Backend & Security", [
            ("FastAPI & Uvicorn:", "Async REST endpoints (/analyze, /samples, /history)"),
            ("SQLite3:", "Users, sessions & isolated scan_runs tables"),
            ("PBKDF2-SHA256:", "Salted password hashing + HttpOnly cookies"),
        ]),
        ("Frontend & Visualization", [
            ("Hospital Light UI:", "Accessible 10-view HTML5 / CSS3 workstation"),
            ("HTML5 Canvas:", "Interactive 3D brain mesh & Tumor Lens slider"),
            ("Streamlit & PDF:", "Secondary Python UI + client-side PDF generator"),
        ]),
    ]
    positions = [(0.6, 1.35), (6.8, 1.35), (0.6, 4.18), (6.8, 4.18)]
    for (x, y), (t_title, t_bullets) in zip(positions, tech_cards):
        add_card(s9, x, y, 5.93, 2.62, title=t_title, bullets=t_bullets, body_size=13.2)

    # ------------------------------------------------------------------
    # Slide 10: Advantages and Disadvantages
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header(s10, "SLIDE 10", "10. Advantages and Disadvantages", "Balanced evaluation of system strengths and current clinical scope boundaries")
    add_card(
        s10, 0.6, 1.35, 5.9, 5.45,
        title="Advantages",
        bullets=[
            ("High Screening Sensitivity:", "100% triage recall ensures tumor cases are not missed."),
            ("Explainable Visuals:", "Grad-CAM heatmaps & U-Net overlays build clinician trust."),
            ("Physical Quantification:", "Converts voxel masks directly into cm³, cm², and mm caliper size."),
            ("Input Safety Guardrail:", "Stage 1 validator blocks screenshots and non-MRI files."),
            ("End-to-End Multi-User Isolation:", "Authenticated sessions with SQLite per-user history & PDF export."),
            ("Fast Inference:", "~18 ms segmentation per slice on Apple Silicon MPS."),
        ],
        fc=C_GREEN_SOFT, ec=C_GREEN, title_color=C_GREEN, body_size=13.2
    )
    add_card(
        s10, 6.8, 1.35, 5.93, 5.45,
        title="Disadvantages / Limitations",
        bullets=[
            ("2D Slice Processing:", "Current U-Net runs on single 2D slices rather than full 3D volumetric stacks."),
            ("Single-Modality Inference:", "Evaluates one MRI slice at a time instead of fusing T1, T1ce, T2, and FLAIR simultaneously."),
            ("No Sub-Compartment Split:", "Outputs unified tumor mask without separating edema vs. necrotic core."),
            ("DICOM Series Decoding:", "3D NIfTI/DICOM headers are inspected locally; live server inference uses 2D PNG/JPG slices."),
            ("Prototype Calibration:", "Requires multi-hospital external clinical validation before diagnostic deployment."),
        ],
        fc=C_CRIMSON_SOFT, ec=C_CRIMSON, title_color=C_CRIMSON, body_size=13.2
    )

    # ------------------------------------------------------------------
    # Slide 11: Future Scope
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header(s11, "SLIDE 11", "11. Future Scope", "Roadmap for clinical scaling, 3D multimodal deep learning, and hospital integration")
    future_items = [
        ("3D Volumetric & Multimodal Segmentation", "Upgrade from 2D U-Net to 3D U-Net / SegResNet fusing T1, T1ce, T2, and FLAIR BraTS volumes with enhancing, necrotic, and edema sub-regions."),
        ("Hospital PACS & DICOMweb Integration", "Connect directly to hospital Orthanc/PACS servers via WADO-RS / STOW-RS for seamless clinical DICOM series ingestion."),
        ("Automated RANO / RECIST Progression", "Extend the Tumor Progression Tracker to calculate longitudinal doubling time and standardized RANO therapy response grades across patient visits."),
        ("Federated Learning & Uncertainty Calibration", "Enable privacy-preserving multi-hospital training and Monte Carlo uncertainty flags for borderline cases alongside PostgreSQL + RBAC scaling."),
    ]
    for idx, (ftitle, fdesc) in enumerate(future_items):
        fy = 1.35 + idx * 1.38
        add_card(s11, 0.6, fy, 12.13, 1.20, bullets=[(ftitle + ":", fdesc)], body_size=13.8)

    # ------------------------------------------------------------------
    # Slide 12: Conclusion
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12)
    add_header(s12, "SLIDE 12", "12. Conclusion", "Summary of deliverables, verification results, and clinical research impact")
    add_card(
        s12, 0.6, 1.35, 12.13, 3.25,
        title="Key Project Takeaways",
        bullets=[
            ("Unified Multistage Pipeline:", "Successfully combined MRI quality validation, ResNet-18 triage (99.54% accuracy / 100% recall), 4-class subtyping (96.80% val accuracy), 2D U-Net segmentation (0.799 Dice), and cm³ physical volumetry."),
            ("Explainable & Interactive:", "Integrated Grad-CAM Layer4 saliency, a split Tumor Lens, and an anatomical 3D Brain Explorer inside a calm Hospital Light interface."),
            ("Production-Structured Backend:", "Implemented end-to-end FastAPI + SQLite authentication (`nv_session`), per-user isolated scan history, PDF/JSON exports, and 33/33 passing automated unit and integration tests."),
        ],
        body_size=14
    )
    thanks = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(4.90), Inches(12.13), Inches(1.75))
    thanks.fill.solid()
    thanks.fill.fore_color.rgb = C_TEAL
    thanks.line.fill.background()
    tb = s12.shapes.add_textbox(Inches(0.9), Inches(5.15), Inches(11.5), Inches(1.25))
    tf = tb.text_frame
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = "Thank You!"
    r1.font.name = "Calibri"
    r1.font.size = Pt(30)
    r1.font.bold = True
    r1.font.color.rgb = C_WHITE
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(6)
    r2 = p2.add_run()
    r2.text = "Questions & Live Demo — NeuroVision AI Research Workstation (http://127.0.0.1:8000)"
    r2.font.name = "Calibri"
    r2.font.size = Pt(15)
    r2.font.color.rgb = C_TEAL_SOFT

    prs.save(str(PPTX_PATH))
    print(f"Generated {PPTX_PATH} with {len(prs.slides)} slides cleanly!")


if __name__ == "__main__":
    build_presentation()
