"""
FastAPI Backend API for Brain MRI Detection, Segmentation, Volumetry, and Explainability.
Provides:
  - POST /analyze: Upload MRI scan for end-to-end multi-stage clinical analysis.
  - POST /analyze_sample: Analyze pre-loaded clinical sample scans.
  - GET /samples: List available test scans.
  - GET /health: System health and hardware acceleration status.
  - Serves static visualizations and built-in interactive dashboard.
"""

import os
import json
import uuid
import base64
import hashlib
import secrets
import socket
import ipaddress
import urllib.parse
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional, Dict, Any, List

import cv2
import torch
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse, Response, RedirectResponse
from pydantic import BaseModel

import config
from src.api.auth_db import AuthDatabase
from src.preprocessing.normalizer import preprocess_scan
from src.preprocessing.mri_validator import validate_brain_mri
from src.models.triage_classifier import build_triage_model
from src.models.unet import build_segmentation_model
from src.xai.gradcam import GradCAM, overlay_cam_on_image
from src.quantification.volumetry import extract_voxel_spacing, compute_tumor_volumetry

app = FastAPI(
    title="AI-Assisted Multistage Brain MRI Analysis API",
    description="Full-stack deep learning pipeline integrating Preprocessing, Triage Detection (ResNet-18), Precision Segmentation (U-Net), Quantitative Volumetry (cm³), and Explainable AI (Grad-CAM).",
    version="2.0.0",
)

# Enable CORS for local dashboards
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API cache for models
_models = {
    "triage": None,
    "gradcam": None,
    "segmentation": None,
    "multiclass": None,
}

API_RUNS_DIR = config.OUTPUT_DIR / "api_runs"
API_RUNS_DIR.mkdir(parents=True, exist_ok=True)

# Mount outputs for image serving
app.mount("/outputs", StaticFiles(directory=str(config.OUTPUT_DIR)), name="outputs")

# Mount frontend static files if directory exists
FRONTEND_DIR = config.BASE_DIR / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def load_ai_models():
    """Lazily load trained model weights onto DEVICE."""
    device = config.DEVICE

    if _models["triage"] is None:
        triage = build_triage_model(backbone="resnet18", pretrained=False, in_channels=1)
        if config.BEST_TRIAGE_MODEL_PATH.is_file():
            ckpt = torch.load(config.BEST_TRIAGE_MODEL_PATH, map_location=device)
            triage.load_state_dict(ckpt["model_state_dict"])
            print(f"[API] Loaded Triage model from {config.BEST_TRIAGE_MODEL_PATH}")
        triage.to(device).eval()
        _models["triage"] = triage

        # Grad-CAM hook on layer4
        target_layer = triage.model.layer4[-1]
        _models["gradcam"] = GradCAM(model=triage, target_layer=target_layer)

    if _models["segmentation"] is None:
        seg = build_segmentation_model(model_name="unet", in_channels=1, out_channels=1)
        if config.BEST_SEGMENTATION_MODEL_PATH.is_file():
            ckpt = torch.load(config.BEST_SEGMENTATION_MODEL_PATH, map_location=device)
            seg.load_state_dict(ckpt["model_state_dict"])
            print(f"[API] Loaded Segmentation model from {config.BEST_SEGMENTATION_MODEL_PATH}")
        seg.to(device).eval()
        _models["segmentation"] = seg

    if _models["multiclass"] is None and config.BEST_MULTICLASS_MODEL_PATH.is_file():
        multi_model = build_triage_model(
            backbone="resnet18",
            pretrained=False,
            in_channels=1,
            num_classes=len(config.CLASSIFICATION_CLASSES),
        )
        ckpt = torch.load(config.BEST_MULTICLASS_MODEL_PATH, map_location=device)
        multi_model.load_state_dict(ckpt["model_state_dict"])
        multi_model.to(device).eval()
        _models["multiclass"] = multi_model
        print(f"[API] Loaded Multi-Class model from {config.BEST_MULTICLASS_MODEL_PATH}")


def np_to_base64_png(img_arr: np.ndarray) -> str:
    """Convert numpy array (RGB or Grayscale) to Base64 data URI."""
    if img_arr.ndim == 3 and img_arr.shape[2] == 3:
        bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR)
    else:
        bgr = img_arr
    _, buf = cv2.imencode(".png", bgr)
    b64 = base64.b64encode(buf).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def run_full_pipeline(
    image_bytes: bytes,
    filename: str,
    sx: float = 1.0,
    sy: float = 1.0,
    sz: float = 3.0,
    do_skull_strip: bool = True,
    triage_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Execute end-to-end multi-stage clinical analysis."""
    load_ai_models()
    device = config.DEVICE

    # 1. Decode raw image (preserve color for Stage 1 validation)
    nparr = np.frombuffer(image_bytes, np.uint8)
    raw_color = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if raw_color is None:
        raw_color = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if raw_color is None:
        raise ValueError(f"Could not decode image: {filename}")

    # Stage 1 Quality Check: Reject non-radiological photos, non-brain scans, and screenshots
    is_valid_mri, val_msg, val_diag = validate_brain_mri(
        raw_color, strict=_runtime_settings["strict_brain_ood_gate"]
    )
    if not is_valid_mri:
        raw_gray = cv2.cvtColor(raw_color, cv2.COLOR_BGR2GRAY) if raw_color.ndim == 3 else raw_color
        run_id = str(uuid.uuid4())[:8]
        empty_mask = np.zeros(config.DEFAULT_IMAGE_SIZE, dtype=np.uint8)
        raw_b64 = np_to_base64_png(raw_gray)
        empty_b64 = np_to_base64_png(empty_mask)

        return {
            "analysis_id": run_id,
            "filename": filename,
            "is_valid_mri": False,
            "quality_check_error": val_msg,
            "tumor_detection_result": "Invalid Input (Not a Brain MRI)",
            "prediction_confidence": 0.0,
            "prediction_confidence_str": "N/A",
            "tumor_volume": "0.0000 cm³",
            "tumor_volume_cm3": 0.0,
            "voxel_volume": "0.000 mm³",
            "stage_breakdown": {
                "stage_1_preprocessing": {
                    "is_valid_mri": False,
                    "status": "Rejected by Stage 1 Quality Check",
                    "reason": val_msg,
                    "diagnostics": val_diag,
                },
                "stage_2_tumor_detection": {
                    "status": "Bypassed (Invalid scan input)",
                },
                "stage_3_precision_segmentation": {
                    "status": "Bypassed (Invalid scan input)",
                },
                "stage_4_quantitative_volumetry": {
                    "status": "Bypassed (Invalid scan input)",
                },
                "stage_5_explainable_visualization": {
                    "status": "Bypassed (Invalid scan input)",
                },
                "stage_6_dashboard": {
                    "status": "Quality Check Alert Generated",
                },
            },
            "input_dimensions": list(raw_gray.shape),
            "target_dimensions": list(config.DEFAULT_IMAGE_SIZE),
            "triage": {
                "is_tumor_present": False,
                "confidence_score": 0.0,
                "confidence_percent": 0.0,
                "decision": f"INVALID (NOT A BRAIN MRI): {val_msg}",
                "model_backbone": "Stage 1 Quality Gate",
            },
            "classification": {
                "predicted_subtype": "Invalid Input (Not a Brain MRI)",
                "subtype_confidence": 0.0,
                "probabilities": {},
            },
            "volumetry": {
                "has_tumor": False,
                "pixel_count": 0,
                "volume_cm3": 0.0,
                "tumor_volume_cm3": 0.0,
                "volume_mm3": 0.0,
                "surface_area_cm2": 0.0,
                "area_cm2": 0.0,
                "surface_area_mm2": 0.0,
                "area_mm2": 0.0,
                "centroid": None,
                "bounding_box": None,
                "max_diameter_mm": 0.0,
                "voxel_dimensions_mm": [sx, sy, sz],
                "voxel_volume_mm3": float(sx * sy * sz),
            },
            "images": {
                "raw_scan": raw_b64,
                "gradcam_heatmap": raw_b64,
                "segmentation_mask": empty_b64,
                "segmentation_overlay": raw_b64,
            },
            "file_urls": {
                "gradcam_overlay": "",
                "segmentation_mask": "",
                "segmentation_overlay": "",
            },
        }

    raw_img = cv2.cvtColor(raw_color, cv2.COLOR_BGR2GRAY) if raw_color.ndim == 3 else raw_color

    # 2. Preprocess scan
    # A) Whole-head scan (do_skull_strip=False): Preserves 100% of cranial dura, calvarium, and meningiomas for classification/triage
    proc_cls_img, _ = preprocess_scan(
        image=raw_img,
        mask=None,
        target_size=config.DEFAULT_IMAGE_SIZE,
        do_skull_strip=False,
        norm_type="z_score",
    )
    img_tensor_cls = torch.from_numpy(proc_cls_img).unsqueeze(0).unsqueeze(0).float().to(device)

    # B) Standard processed scan for segmentation display
    proc_img, _ = preprocess_scan(
        image=raw_img,
        mask=None,
        target_size=config.DEFAULT_IMAGE_SIZE,
        do_skull_strip=do_skull_strip,
        norm_type="z_score",
    )
    img_tensor = torch.from_numpy(proc_img).unsqueeze(0).unsqueeze(0).float().to(device)

    # 3. Stage 1: Triage Classification (evaluates whole-head features)
    triage_model = _models["triage"]
    with torch.no_grad():
        tumor_prob = triage_model.predict_proba(img_tensor_cls).item()

    is_tumor = bool(tumor_prob >= triage_threshold)
    triage_decision = "TUMOR DETECTED (POSITIVE)" if is_tumor else "NO TUMOR (NEGATIVE)"

    # 4. Explainable AI: Grad-CAM Saliency Map
    gradcam = _models["gradcam"]
    cam_mask = gradcam.generate_cam(img_tensor)
    _, gradcam_overlay = overlay_cam_on_image(
        image=proc_img,
        cam_mask=cam_mask,
        alpha=0.5,
    )

    # 5. Stage 3: Precision Segmentation (run if tumor detected)
    seg_model = _models["segmentation"]
    with torch.no_grad():
        pred_mask_tensor = seg_model.predict_mask(img_tensor, threshold=0.5)
        pred_mask = pred_mask_tensor.squeeze().cpu().numpy()

    # If Stage 2 triage predicts No Tumor (not suspicious), bypass segmentation
    if not is_tumor:
        pred_mask = np.zeros_like(pred_mask)

    # 6. Stage 4: Quantitative Volumetry (Voxel Volume = Δx × Δy × Δz, Tumor Volume = N_voxels × Voxel Volume in cm³)
    vol_metrics = compute_tumor_volumetry(pred_mask, voxel_spacing=(sx, sy, sz))

    # 7. Generate Overlays
    norm_img = ((proc_img - proc_img.min()) / (proc_img.max() - proc_img.min() + 1e-8) * 255).astype(np.uint8)
    seg_overlay = cv2.cvtColor(norm_img, cv2.COLOR_GRAY2RGB)
    if vol_metrics["has_tumor"]:
        seg_overlay[pred_mask > 0.5] = [255, 40, 40]  # Red lesion
        bb = vol_metrics["bounding_box"]
        if bb:
            cv2.rectangle(
                seg_overlay,
                (bb["x"], bb["y"]),
                (bb["x"] + bb["width_px"], bb["y"] + bb["height_px"]),
                (40, 255, 40),
                2,
            )
        c = vol_metrics["centroid"]
        if c:
            cv2.circle(seg_overlay, c, 4, (255, 255, 0), -1)

    # Save artifact files for reference
    run_id = str(uuid.uuid4())[:8]
    run_dir = API_RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(run_dir / "raw.png"), raw_img)
    cv2.imwrite(str(run_dir / "gradcam_overlay.png"), cv2.cvtColor(gradcam_overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(run_dir / "mask.png"), (pred_mask * 255).astype(np.uint8))
    cv2.imwrite(str(run_dir / "seg_overlay.png"), cv2.cvtColor(seg_overlay, cv2.COLOR_RGB2BGR))

    # Multi-class pathological subtyping with Hierarchical Consistency
    multiclass_info = None
    if _models.get("multiclass") is not None:
        with torch.no_grad():
            m_probs = _models["multiclass"].predict_proba(img_tensor_cls)[0].cpu().numpy()

        tumor_classes = [c for c in config.CLASSIFICATION_CLASSES if c != "notumor"]
        tumor_indices = [config.CLASSIFICATION_CLASSES.index(c) for c in tumor_classes]

        if is_tumor or vol_metrics["has_tumor"]:
            # Tumor detected: Select best subtype among tumor classes
            sub_probs = m_probs[tumor_indices]
            norm_sub_probs = sub_probs / (np.sum(sub_probs) + 1e-8)
            best_sub_idx = int(np.argmax(norm_sub_probs))
            clean_name = tumor_classes[best_sub_idx].capitalize()
            conf = round(float(norm_sub_probs[best_sub_idx]) * 100, 2)
            prob_dict = {
                c.capitalize(): round(float(p) * 100, 2)
                for c, p in zip(tumor_classes, norm_sub_probs)
            }
        else:
            clean_name = "No Tumor"
            notumor_idx = config.CLASSIFICATION_CLASSES.index("notumor")
            conf = round(float(m_probs[notumor_idx]) * 100, 2)
            prob_dict = {
                ("No Tumor" if c == "notumor" else c.capitalize()): round(float(p) * 100, 2)
                for c, p in zip(config.CLASSIFICATION_CLASSES, m_probs)
            }

        multiclass_info = {
            "predicted_subtype": clean_name,
            "subtype_confidence": conf,
            "probabilities": prob_dict,
        }

    return {
        "analysis_id": run_id,
        "filename": filename,
        "is_valid_mri": True,
        # Core output fields
        "tumor_detection_result": "Tumor" if is_tumor else "No Tumor",
        "prediction_confidence": round(tumor_prob * 100, 2),
        "prediction_confidence_str": f"{tumor_prob * 100:.2f}%",
        "tumor_volume": f"{vol_metrics['tumor_volume_cm3']:.4f} cm³",
        "tumor_volume_cm3": vol_metrics["tumor_volume_cm3"],
        "voxel_volume": f"{vol_metrics['voxel_volume_mm3']:.3f} mm³",
        "stage_breakdown": {
            "stage_1_preprocessing": {
                "skull_stripped": do_skull_strip,
                "target_size": list(config.DEFAULT_IMAGE_SIZE),
                "normalization": "z_score",
            },
            "stage_2_tumor_detection": {
                "model": "ResNet-18 (CNN)",
                "result": "Tumor" if is_tumor else "No Tumor",
                "confidence_percent": round(tumor_prob * 100, 2),
                "is_suspicious": is_tumor,
            },
            "stage_3_precision_segmentation": {
                "model": "2D U-Net",
                "status": "Segmented" if is_tumor else "Bypassed (Healthy scan)",
                "tumor_pixels": vol_metrics["pixel_count"],
            },
            "stage_4_quantitative_volumetry": {
                "voxel_dimensions_mm": [sx, sy, sz],
                "voxel_volume_mm3": vol_metrics["voxel_volume_mm3"],
                "tumor_volume_cm3": vol_metrics["tumor_volume_cm3"],
                "surface_area_cm2": vol_metrics["surface_area_cm2"],
                "centroid": vol_metrics.get("centroid"),
                "max_diameter_mm": vol_metrics.get("max_diameter_mm", 0.0),
            },
            "stage_5_explainable_visualization": {
                "method": "Grad-CAM",
                "target_layer": "layer4",
                "heatmap_overlay": True,
            },
            "stage_6_dashboard": {
                "combined_visual_report": True,
            },
        },
        "input_dimensions": list(raw_img.shape),
        "target_dimensions": list(config.DEFAULT_IMAGE_SIZE),
        "triage": {
            "is_tumor_present": is_tumor,
            "confidence_score": round(tumor_prob, 4),
            "confidence_percent": round(tumor_prob * 100, 2),
            "decision": triage_decision,
            "model_backbone": config.TRIAGE_BACKBONE,
        },
        "classification": multiclass_info,
        "volumetry": vol_metrics,
        "images": {
            "raw_scan": np_to_base64_png(raw_img),
            "gradcam_heatmap": np_to_base64_png(gradcam_overlay),
            "segmentation_mask": np_to_base64_png((pred_mask * 255).astype(np.uint8)),
            "segmentation_overlay": np_to_base64_png(seg_overlay),
        },
        "file_urls": {
            "gradcam_overlay": f"/outputs/api_runs/{run_id}/gradcam_overlay.png",
            "segmentation_mask": f"/outputs/api_runs/{run_id}/mask.png",
            "segmentation_overlay": f"/outputs/api_runs/{run_id}/seg_overlay.png",
        },
    }


SESSION_COOKIE_NAME = "nv_session"
auth_db = AuthDatabase(
    db_path=config.OUTPUT_DIR / "neurovision.db",
    legacy_users_json=config.OUTPUT_DIR / "users.json",
)


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str


class AdminCreateUserRequest(BaseModel):
    username: str
    email: str
    password: str
    role: str = "researcher"


class AdminUpdateUserRequest(BaseModel):
    role: Optional[str] = None
    is_active: Optional[bool] = None
    new_password: Optional[str] = None


class AdminSettingsRequest(BaseModel):
    strict_brain_ood_gate: bool = True
    default_triage_threshold: float = 0.5
    default_skull_strip: bool = True
    allow_public_registration: bool = True


_runtime_settings: Dict[str, Any] = {
    "strict_brain_ood_gate": True,
    "default_triage_threshold": 0.5,
    "default_skull_strip": True,
    "allow_public_registration": True,
}


def _extract_token(request: Request) -> Optional[str]:
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token:
        return cookie_token
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return None


def require_current_user(request: Request) -> Dict[str, Any]:
    """Verify session token from HttpOnly cookie or Bearer header."""
    token = _extract_token(request)
    user = auth_db.get_user_by_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def require_admin_user(user: Dict[str, Any] = Depends(require_current_user)) -> Dict[str, Any]:
    """Require an authenticated user with the 'admin' role."""
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Administrator privileges required.")
    return user


def _attach_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=7 * 24 * 3600,
        path="/",
    )


@app.get("/")
def serve_dashboard(request: Request):
    """Serve the authenticated web dashboard, otherwise redirect to login."""
    if not auth_db.get_user_by_token(_extract_token(request)):
        return RedirectResponse(url="/login", status_code=302)
    index_html = FRONTEND_DIR / "index.html"
    if index_html.is_file():
        return FileResponse(str(index_html))
    return {
        "message": "AI-Assisted Multistage Brain MRI Analysis Backend is Running",
        "docs_url": "/docs",
        "analyze_endpoint": "/analyze",
    }


@app.get("/favicon.ico", include_in_schema=False)
@app.get("/apple-touch-icon.png", include_in_schema=False)
@app.get("/apple-touch-icon-precomposed.png", include_in_schema=False)
def serve_favicon():
    """Return an inline SVG favicon to avoid browser 404s."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<rect width="32" height="32" rx="8" fill="#102e3c"/>'
        '<text x="16" y="22" font-size="18" text-anchor="middle" fill="#51e2ef">*</text>'
        '</svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/.well-known/appspecific/com.chrome.devtools.json", include_in_schema=False)
def chrome_devtools_probe():
    """Silence Chromium/Brave DevTools workspace probe 404 in browser console."""
    return JSONResponse(content={})


@app.get("/robots.txt", include_in_schema=False)
def serve_robots():
    return Response(content="User-agent: *\nDisallow:\n", media_type="text/plain")


@app.get("/index.html", include_in_schema=False)
def redirect_index():
    return RedirectResponse(url="/", status_code=302)


@app.get("/admin", include_in_schema=False)
def redirect_admin():
    return RedirectResponse(url="/#admin", status_code=302)


@app.get("/login")
def serve_login(request: Request):
    """Serve login page, or redirect authenticated sessions straight to workstation."""
    if auth_db.get_user_by_token(_extract_token(request)):
        return RedirectResponse(url="/", status_code=302)
    login_html = FRONTEND_DIR / "login.html"
    if login_html.is_file():
        return FileResponse(str(login_html))
    raise HTTPException(status_code=404, detail="login.html not found")


@app.get("/auth/me")
def get_current_session(user: Dict[str, Any] = Depends(require_current_user)):
    """Verify active session and return the signed-in user's profile."""
    return {
        "authenticated": True,
        "user": {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"],
            "role": user.get("role", "researcher"),
        },
        "defaults": {
            "triage_threshold": _runtime_settings["default_triage_threshold"],
            "do_skull_strip": _runtime_settings["default_skull_strip"],
            "strict_brain_ood_gate": _runtime_settings["strict_brain_ood_gate"],
        },
    }


@app.post("/auth/register")
def register_user(payload: RegisterRequest):
    """Register a new workstation account, persist session, and set HttpOnly cookie."""
    if not _runtime_settings["allow_public_registration"]:
        raise HTTPException(
            status_code=403,
            detail="Self-registration is currently disabled by the system administrator.",
        )

    username = payload.username.strip()
    email = payload.email.strip().lower()
    password = payload.password
    if not username or len(username) < 2:
        raise HTTPException(status_code=400, detail="Username must be at least 2 characters.")
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if len(password) < 4:
        raise HTTPException(status_code=400, detail="Password must be at least 4 characters.")

    try:
        created = auth_db.register_user(username=username, email=email, password=password)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    res = JSONResponse(
        content={
            "authenticated": True,
            "token": created["token"],
            "user": {
                "id": created["id"],
                "username": created["username"],
                "email": created["email"],
                "role": created.get("role", "researcher"),
            },
        }
    )
    _attach_session_cookie(res, created["token"])
    return res


@app.post("/auth/login")
def login_user(payload: LoginRequest):
    """Authenticate by username or email, create server session, and set HttpOnly cookie."""
    identifier = payload.username.strip()
    password = payload.password
    if not identifier or not password:
        raise HTTPException(status_code=400, detail="Username and password are required.")

    try:
        user = auth_db.authenticate_user(identifier=identifier, password=password)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    res = JSONResponse(
        content={
            "authenticated": True,
            "token": user["token"],
            "user": {
                "id": user["id"],
                "username": user["username"],
                "email": user["email"],
                "role": user.get("role", "researcher"),
            },
        }
    )
    _attach_session_cookie(res, user["token"])
    return res


@app.post("/auth/logout")
def logout_user(request: Request):
    """Revoke server session token and clear session cookie."""
    auth_db.revoke_session(_extract_token(request))
    res = JSONResponse(content={"authenticated": False})
    res.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return res


@app.get("/synopsis")
def serve_synopsis():
    """Serve the official print-ready project synopsis document."""
    synopsis_path = config.BASE_DIR / "synopsis.html"
    if synopsis_path.is_file():
        return FileResponse(str(synopsis_path))
    raise HTTPException(status_code=404, detail="synopsis.html not found")


@app.get("/presentation")
def serve_presentation():
    """Serve the project presentation slides."""
    slides_path = config.BASE_DIR / "presentation_slides.html"
    if slides_path.is_file():
        return FileResponse(str(slides_path))
    raise HTTPException(status_code=404, detail="presentation_slides.html not found")


@app.get("/flowchart")
def serve_flowchart():
    """Serve Figure 3.1 system flowchart SVG."""
    svg_path = config.OUTPUT_DIR / "system_flowchart.svg"
    if svg_path.is_file():
        return FileResponse(str(svg_path), media_type="image/svg+xml")
    raise HTTPException(status_code=404, detail="system_flowchart.svg not found")


@app.get("/health")
def health_check():
    """Health status and GPU/MPS device info."""
    return {
        "status": "online",
        "device": str(config.DEVICE),
        "models_available": {
            "triage_checkpoint": config.BEST_TRIAGE_MODEL_PATH.is_file(),
            "segmentation_checkpoint": config.BEST_SEGMENTATION_MODEL_PATH.is_file(),
        },
    }


_samples_cache = None


def get_sample_scans():
    """Return cached sample scan metadata and thumbnails (used by routes & Streamlit)."""
    global _samples_cache
    if _samples_cache is not None:
        return {"samples": _samples_cache}

    def _get_thumb(path_obj):
        try:
            im = cv2.imread(str(path_obj), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                im_sm = cv2.resize(im, (120, 120))
                _, buf = cv2.imencode(".png", im_sm)
                return f"data:image/png;base64,{base64.b64encode(buf).decode('utf-8')}"
        except Exception:
            pass
        return ""

    samples = []
    clinical_meta = {
        "Glioma": {
            "desc": "Intra-axial Glial Neoplasm",
            "anatomy": "Frontal / Temporal Lobe",
            "grade": "High Grade (HGG)",
        },
        "Meningioma": {
            "desc": "Extra-axial Dural Mass",
            "anatomy": "Parasagittal / Convexity",
            "grade": "WHO Grade I-II",
        },
        "Pituitary tumor": {
            "desc": "Sellar / Suprasellar Adenoma",
            "anatomy": "Hypophysis / Chiasm",
            "grade": "Macroadenoma",
        },
    }

    # Collect 1 sample from each segmentation class (local DATASET first, bundled samples/ fallback)
    bundled_dir = config.BASE_DIR / "samples"
    bundled_map = {
        "Glioma": bundled_dir / "glioma.png",
        "Meningioma": bundled_dir / "meningioma.png",
        "Pituitary tumor": bundled_dir / "pituitary.png",
    }

    for cls_name in ["Glioma", "Meningioma", "Pituitary tumor"]:
        cls_dir = config.SEGMENTATION_DIR / cls_name
        scans = [p for p in cls_dir.glob("*.png") if not p.name.endswith("_mask.png")] if cls_dir.is_dir() else []
        chosen = scans[0] if scans else (bundled_map[cls_name] if bundled_map[cls_name].is_file() else None)
        if chosen is not None:
            meta = clinical_meta.get(cls_name, {})
            samples.append({
                "id": f"seg_{cls_name.lower()}",
                "name": f"{cls_name} ({chosen.name})",
                "filename": chosen.name,
                "path": str(chosen),
                "category": cls_name,
                "expected": "Tumor Present",
                "description": meta.get("desc", cls_name),
                "anatomy": meta.get("anatomy", "Cerebral"),
                "thumbnail": _get_thumb(chosen),
            })

    no_tumor_dir = config.CLASSIFICATION_TRAIN_DIR / "notumor"
    healthy_scans = [p for p in no_tumor_dir.glob("*") if p.is_file() and not p.name.startswith(".")] if no_tumor_dir.is_dir() else []
    bundled_healthy = bundled_dir / "healthy.png"
    chosen_healthy = healthy_scans[0] if healthy_scans else (bundled_healthy if bundled_healthy.is_file() else None)
    if chosen_healthy is not None:
        samples.append({
            "id": "healthy_scan",
            "name": f"Healthy Control ({chosen_healthy.name})",
            "filename": chosen_healthy.name,
            "path": str(chosen_healthy),
            "category": "Healthy",
            "expected": "No Tumor",
            "description": "Non-Neoplastic Brain",
            "anatomy": "Normal Parenchyma",
            "thumbnail": _get_thumb(chosen_healthy),
        })

    _samples_cache = samples
    return {"samples": samples}


@app.get("/samples")
def list_sample_scans(user: Dict[str, Any] = Depends(require_current_user)):
    """Authenticated endpoint returning clinical benchmark samples."""
    return get_sample_scans()


@app.get("/history")
def list_user_history(user: Dict[str, Any] = Depends(require_current_user)):
    """Return MRI analysis runs belonging solely to the authenticated user."""
    return {"history": auth_db.list_user_runs(user["id"])}


@app.get("/history/{analysis_id}")
def get_user_history_item(analysis_id: str, user: Dict[str, Any] = Depends(require_current_user)):
    """Fetch a single saved MRI analysis report belonging to the authenticated user."""
    record = auth_db.get_user_run_detail(user["id"], analysis_id)
    if not record:
        raise HTTPException(status_code=404, detail="Scan run not found for current account.")
    return JSONResponse(content=record)


@app.delete("/history")
def clear_user_history(user: Dict[str, Any] = Depends(require_current_user)):
    """Delete all saved scan runs for the authenticated user."""
    auth_db.clear_user_runs(user["id"])
    return {"cleared": True}


@app.post("/analyze")
async def analyze_mri_upload(
    file: UploadFile = File(...),
    spacing_x: float = Form(1.0),
    spacing_y: float = Form(1.0),
    slice_thickness_z: float = Form(3.0),
    do_skull_strip: bool = Form(True),
    triage_threshold: float = Form(0.5),
    user: Dict[str, Any] = Depends(require_current_user),
):
    """
    Accept an uploaded MRI scan file and run the full AI diagnostic pipeline
    scoped to the authenticated user account.
    """
    try:
        content = await file.read()
        result = run_full_pipeline(
            image_bytes=content,
            filename=file.filename or "upload.png",
            sx=spacing_x,
            sy=spacing_y,
            sz=slice_thickness_z,
            do_skull_strip=do_skull_strip,
            triage_threshold=triage_threshold,
        )
        result["owner"] = user["username"]
        auth_db.save_scan_run(user["id"], result)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class AnalyzeUrlRequest(BaseModel):
    image_url: str
    spacing_x: float = 1.0
    spacing_y: float = 1.0
    slice_thickness_z: float = 3.0
    do_skull_strip: bool = True
    triage_threshold: float = 0.5


def _validate_public_url(raw_url: str) -> str:
    parsed = urllib.parse.urlsplit((raw_url or "").strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=400, detail="Only valid http/https image URLs are supported.")

    hostname = parsed.hostname.strip().lower()
    if hostname in ("localhost", "ip6-localhost") or hostname.endswith(".local"):
        raise HTTPException(status_code=400, detail="Local or private host URLs are not allowed.")

    try:
        infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except OSError:
        raise HTTPException(status_code=400, detail=f"Could not resolve host '{hostname}'.")

    if not infos:
        raise HTTPException(status_code=400, detail="No public IP resolved for host.")

    for info in infos:
        ip_str = info[4][0].split("%")[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise HTTPException(status_code=400, detail="Private or internal IP addresses are not allowed.")
    return parsed.geturl()


def _download_public_image(image_url: str, max_bytes: int = 15 * 1024 * 1024) -> tuple[bytes, str]:
    current_url = _validate_public_url(image_url)

    class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            abs_url = urllib.parse.urljoin(req.full_url, newurl)
            _validate_public_url(abs_url)
            return super().redirect_request(req, fp, code, msg, headers, abs_url)

    opener = urllib.request.build_opener(_SafeRedirectHandler())
    req = urllib.request.Request(
        current_url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        },
    )
    try:
        with opener.open(req, timeout=12) as resp:
            content_type = (resp.headers.get("Content-Type") or "").lower()
            raw = resp.read(max_bytes + 1)
    except HTTPException:
        raise
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not download dragged image URL: {exc}")

    if len(raw) > max_bytes:
        raise HTTPException(status_code=400, detail="Dragged image exceeds 15 MB limit.")
    if not raw:
        raise HTTPException(status_code=400, detail="Downloaded URL returned empty content.")

    decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        if "text/html" in content_type:
            raise HTTPException(
                status_code=400,
                detail="Dragged link points to a web page instead of an image file. Drag the image thumbnail directly or save the image locally.",
            )
        raise HTTPException(status_code=400, detail="Dragged URL does not contain a supported image (PNG/JPG/WEBP/BMP).")

    url_path = urllib.parse.urlsplit(current_url).path
    name = Path(url_path).name or "web_drag_mri.png"
    if "." not in name:
        name += ".png"
    return raw, name


@app.post("/analyze_url")
def analyze_mri_from_url(
    payload: AnalyzeUrlRequest,
    user: Dict[str, Any] = Depends(require_current_user),
):
    """Fetch a public dragged web image URL safely and run the full MRI pipeline."""
    content, filename = _download_public_image(payload.image_url)
    try:
        result = run_full_pipeline(
            image_bytes=content,
            filename=filename,
            sx=payload.spacing_x,
            sy=payload.spacing_y,
            sz=payload.slice_thickness_z,
            do_skull_strip=payload.do_skull_strip,
            triage_threshold=payload.triage_threshold,
        )
        result["owner"] = user["username"]
        auth_db.save_scan_run(user["id"], result)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze_sample")
def analyze_predefined_sample(
    sample_id: str = Form(...),
    spacing_x: float = Form(1.0),
    spacing_y: float = Form(1.0),
    slice_thickness_z: float = Form(3.0),
    do_skull_strip: bool = Form(True),
    user: Dict[str, Any] = Depends(require_current_user),
):
    """Analyze one of the pre-loaded sample scans for the authenticated user."""
    samples = get_sample_scans()["samples"]
    match = next((s for s in samples if s["id"] == sample_id), None)
    if not match:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

    with open(match["path"], "rb") as f:
        content = f.read()

    result = run_full_pipeline(
        image_bytes=content,
        filename=Path(match["path"]).name,
        sx=spacing_x,
        sy=spacing_y,
        sz=slice_thickness_z,
        do_skull_strip=do_skull_strip,
    )
    result["sample_info"] = match
    result["owner"] = user["username"]
    auth_db.save_scan_run(user["id"], result)
    return JSONResponse(content=result)


# ==========================================
# Admin Console Endpoints (RBAC: admin only)
# ==========================================
def _ckpt_meta(name: str, path: Path, loaded: bool) -> Dict[str, Any]:
    exists = path.is_file()
    size_mb = round(path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
    return {
        "name": name,
        "filename": path.name,
        "available": exists,
        "loaded_in_memory": loaded,
        "size_mb": size_mb,
    }


@app.get("/admin/overview")
def admin_overview(admin: Dict[str, Any] = Depends(require_admin_user)):
    """System KPIs, model checkpoint status, runtime pipeline settings, and audit logs."""
    overview = auth_db.get_admin_overview()
    ood_path = config.CHECKPOINT_DIR / "brain_ood_profile.npz"
    models_telemetry = [
        _ckpt_meta("Binary Triage (ResNet-18)", config.BEST_TRIAGE_MODEL_PATH, _models["triage"] is not None),
        _ckpt_meta("Lesion Segmentation (2D U-Net)", config.BEST_SEGMENTATION_MODEL_PATH, _models["segmentation"] is not None),
        _ckpt_meta("4-Class Subtyping (ResNet-18)", config.BEST_MULTICLASS_MODEL_PATH, _models["multiclass"] is not None),
        _ckpt_meta("Brain-Only OOD Profile (NPZ)", ood_path, ood_path.is_file()),
    ]
    return {
        "overview": overview,
        "system": {
            "device": str(config.DEVICE).upper(),
            "torch_version": torch.__version__,
            "dataset_present": config.DATASET_DIR.is_dir(),
            "models": models_telemetry,
        },
        "settings": dict(_runtime_settings),
        "audit_logs": auth_db.list_audit_logs(limit=40),
    }


@app.put("/admin/settings")
def admin_update_settings(
    payload: AdminSettingsRequest,
    admin: Dict[str, Any] = Depends(require_admin_user),
):
    """Update runtime MRI pipeline and registration controls."""
    if not (0.1 <= payload.default_triage_threshold <= 0.95):
        raise HTTPException(status_code=400, detail="Default triage threshold must be between 0.10 and 0.95.")
    _runtime_settings["strict_brain_ood_gate"] = bool(payload.strict_brain_ood_gate)
    _runtime_settings["default_triage_threshold"] = round(float(payload.default_triage_threshold), 2)
    _runtime_settings["default_skull_strip"] = bool(payload.default_skull_strip)
    _runtime_settings["allow_public_registration"] = bool(payload.allow_public_registration)
    auth_db.log_audit(
        admin["username"],
        "ADMIN_UPDATE_SETTINGS",
        "system_settings",
        (
            f"strict_ood={_runtime_settings['strict_brain_ood_gate']}, "
            f"thresh={_runtime_settings['default_triage_threshold']}, "
            f"skull={_runtime_settings['default_skull_strip']}, "
            f"reg={_runtime_settings['allow_public_registration']}"
        ),
    )
    return {"settings": dict(_runtime_settings)}


@app.get("/admin/users")
def admin_list_users(admin: Dict[str, Any] = Depends(require_admin_user)):
    """List all workstation accounts with role, status, session count, and scan count."""
    return {"users": auth_db.list_all_users()}


@app.post("/admin/users")
def admin_create_user(
    payload: AdminCreateUserRequest,
    admin: Dict[str, Any] = Depends(require_admin_user),
):
    """Create a user or administrator account from the Admin Panel."""
    username = payload.username.strip()
    email = payload.email.strip().lower()
    if not username or len(username) < 2:
        raise HTTPException(status_code=400, detail="Username must be at least 2 characters.")
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if len(payload.password) < 4:
        raise HTTPException(status_code=400, detail="Password must be at least 4 characters.")
    try:
        created = auth_db.create_user_admin(
            actor_username=admin["username"],
            username=username,
            email=email,
            password=payload.password,
            role=payload.role,
        )
        return {"user": created}
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.patch("/admin/users/{user_id}")
def admin_update_user(
    user_id: int,
    payload: AdminUpdateUserRequest,
    admin: Dict[str, Any] = Depends(require_admin_user),
):
    """Update a user's role, active status, or password."""
    try:
        updated = auth_db.update_user_admin(
            target_user_id=user_id,
            actor=admin,
            role=payload.role,
            is_active=payload.is_active,
            new_password=payload.new_password,
        )
        return {"user": updated}
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/admin/users/{user_id}")
def admin_delete_user(user_id: int, admin: Dict[str, Any] = Depends(require_admin_user)):
    """Delete a non-self user account and all associated sessions/scans."""
    try:
        auth_db.delete_user_admin(target_user_id=user_id, actor=admin)
        return {"deleted": True, "user_id": user_id}
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/admin/scans")
def admin_list_scans(admin: Dict[str, Any] = Depends(require_admin_user)):
    """List recent MRI scan analyses across all accounts."""
    return {"scans": auth_db.admin_list_all_runs(limit=100)}


@app.get("/admin/scans/{analysis_id}")
def admin_get_scan_detail(analysis_id: str, admin: Dict[str, Any] = Depends(require_admin_user)):
    """Fetch any user's MRI analysis record for clinical/admin review."""
    record = auth_db.admin_get_run_detail(analysis_id)
    if not record:
        raise HTTPException(status_code=404, detail="Scan run not found.")
    return JSONResponse(content=record)


@app.delete("/admin/scans/{analysis_id}")
def admin_delete_scan(analysis_id: str, admin: Dict[str, Any] = Depends(require_admin_user)):
    """Delete an MRI scan analysis record by analysis ID."""
    ok = auth_db.admin_delete_run(analysis_id, admin["username"])
    if not ok:
        raise HTTPException(status_code=404, detail="Scan run not found.")
    return {"deleted": True, "analysis_id": analysis_id}


@app.get("/admin/audit")
def admin_get_audit(admin: Dict[str, Any] = Depends(require_admin_user)):
    """Fetch recent security and administrative audit events."""
    return {"audit_logs": auth_db.list_audit_logs(limit=60)}
