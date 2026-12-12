"""
Build Brain MRI Out-of-Distribution (OOD) feature profile (checkpoints/brain_ood_profile.npz)
using ImageNet-pretrained ResNet-18 embeddings from cached local weights.
Used by Stage 1 validator to ensure only genuine Brain MRIs proceed to analysis.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
import torchvision.models as models

import config


PROFILE_PATH = config.CHECKPOINT_DIR / "brain_ood_profile.npz"


def build_profile(max_per_class: int = 500, num_clusters: int = 24) -> None:
    device = config.DEVICE
    base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    extractor = torch.nn.Sequential(*list(base.children())[:-1]).to(device).eval()

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def extract_batch(grays):
        arrs = [
            cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            for g in grays
        ]
        t = torch.from_numpy(np.stack(arrs)).unsqueeze(1).repeat(1, 3, 1, 1).to(device)
        t = (t - im_mean) / im_std
        with torch.no_grad():
            return extractor(t).flatten(1).cpu().numpy().astype(np.float32)

    train_grays = []
    for cls in config.CLASSIFICATION_CLASSES:
        cls_dir = config.CLASSIFICATION_TRAIN_DIR / cls
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.glob("*"))[:max_per_class]:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                train_grays.append(im)

    for cls in config.SEGMENTATION_CLASSES:
        cls_dir = config.SEGMENTATION_DIR / cls
        if not cls_dir.is_dir():
            continue
        scans = [p for p in sorted(cls_dir.glob("*.png")) if not p.name.endswith("_mask.png")][:150]
        for p in scans:
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                train_grays.append(im)

    print(f"Extracting 512-D embeddings from {len(train_grays)} training Brain MRIs...")
    feats = []
    for i in range(0, len(train_grays), 64):
        feats.append(extract_batch(train_grays[i : i + 64]))
    X = np.vstack(feats).astype(np.float64)

    # Regularized covariance for Mahalanobis distance
    mu = X.mean(axis=0)
    cov = np.cov(X, rowvar=False) + np.eye(X.shape[1]) * 0.5
    inv_cov = np.linalg.inv(cov)

    # Spherical K-means for multi-view (Axial / Coronal / Sagittal) cosine prototypes
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    rng = np.random.default_rng(42)
    centers = Xn[rng.choice(len(Xn), size=num_clusters, replace=False)].copy()
    for _ in range(30):
        assign = np.argmax(Xn @ centers.T, axis=1)
        for k in range(num_clusters):
            pts = Xn[assign == k]
            if len(pts):
                c = pts.mean(axis=0)
                centers[k] = c / (np.linalg.norm(c) + 1e-12)

    np.savez_compressed(
        PROFILE_PATH,
        mu=mu.astype(np.float32),
        inv_cov=inv_cov.astype(np.float32),
        centers=centers.astype(np.float32),
    )
    print(f"Saved Brain MRI OOD profile to {PROFILE_PATH} ({PROFILE_PATH.stat().st_size / 1024:.1f} KB)")

    # Evaluate on held-out 1,311 Testing Brain MRIs
    test_grays = []
    for cls in config.CLASSIFICATION_CLASSES:
        cls_dir = config.CLASSIFICATION_TEST_DIR / cls
        if cls_dir.is_dir():
            for p in sorted(cls_dir.glob("*")):
                im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    test_grays.append(im)

    te_feats = []
    for i in range(0, len(test_grays), 64):
        te_feats.append(extract_batch(test_grays[i : i + 64]))
    X_te = np.vstack(te_feats)

    X_te_t = torch.from_numpy(X_te)
    X_te_nt = X_te_t / (torch.norm(X_te_t, dim=1, keepdim=True) + 1e-12)
    c_t = torch.from_numpy(centers.astype(np.float32))
    mu_t = torch.from_numpy(mu.astype(np.float32))
    inv_t = torch.from_numpy(inv_cov.astype(np.float32))

    cos_sims = torch.max(X_te_nt @ c_t.T, dim=1).values.numpy()
    diff = X_te_t - mu_t
    maha_dists = torch.sqrt(torch.clamp(torch.sum((diff @ inv_t) * diff, dim=1), min=0.0)).numpy()

    print(f"Held-out Brain MRI test set ({len(X_te)} scans):")
    print(f"  Cosine sim  min={cos_sims.min():.4f}, p0.5={np.percentile(cos_sims, 0.5):.4f}, p5={np.percentile(cos_sims, 5):.4f}, median={np.median(cos_sims):.4f}")
    print(f"  Mahalanobis p50={np.median(maha_dists):.2f}, p95={np.percentile(maha_dists, 95):.2f}, p99={np.percentile(maha_dists, 99):.2f}, max={maha_dists.max():.2f}")


if __name__ == "__main__":
    build_profile()
