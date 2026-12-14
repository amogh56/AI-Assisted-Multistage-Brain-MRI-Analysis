"""
Convert FreeSurfer cortical surface archive (pial_Full_obj.tar.bz2 containing
lh.pial.obj and rh.pial.obj) into a compact, web-ready 3D anatomical mesh JSON
with pre-computed sulcal ambient occlusion depth and consistent outward winding.
"""

import json
import sys
import tarfile
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ARCHIVE = Path("/Users/amoghyalameli/Desktop/pial_Full_obj.tar.bz2")
OUTPUT_JSON = BASE_DIR / "frontend" / "assets" / "pial_brain.json"


def load_obj_from_tar(tf: tarfile.TarFile, member_name: str):
    f = tf.extractfile(member_name)
    if f is None:
        raise FileNotFoundError(f"Missing '{member_name}' inside archive")
    verts = []
    faces = []
    for raw in f:
        s = raw.decode("utf-8", errors="ignore").strip()
        if s.startswith("v "):
            p = s.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif s.startswith("f "):
            p = s.split()[1:4]
            faces.append(
                (
                    int(p[0].split("/")[0]) - 1,
                    int(p[1].split("/")[0]) - 1,
                    int(p[2].split("/")[0]) - 1,
                )
            )
    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


def compute_vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    fn = np.cross(e1, e2)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norms, 1e-6)


def compute_sulcal_ao(v: np.ndarray, f: np.ndarray, vn: np.ndarray, iters: int = 8) -> np.ndarray:
    """Estimate gyral crown vs sulcal valley depth from multi-step mesh smoothing."""
    smooth = v.copy()
    edges_a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    edges_b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    deg = np.bincount(edges_a, minlength=len(v)).astype(np.float32)
    deg = np.maximum(deg, 1.0)[:, None]

    for _ in range(iters):
        acc = np.zeros_like(smooth)
        np.add.at(acc, edges_a, smooth[edges_b])
        smooth = 0.55 * (acc / deg) + 0.45 * smooth

    # Positive dot => gyral crest (sticks outward); negative => deep sulcus valley
    depth = np.sum((v - smooth) * vn, axis=1)
    lo, hi = np.percentile(depth, [4, 96])
    crease = np.clip((depth - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
    return (0.12 + 0.88 * crease).astype(np.float32)


def decimate_hemisphere(v: np.ndarray, f: np.ndarray, cell_mm: float = 6.2):
    vn = compute_vertex_normals(v, f)
    crease = compute_sulcal_ao(v, f, vn, iters=10)

    q = np.floor(v / cell_mm).astype(np.int32)
    _, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    num_c = len(counts)

    cv = np.zeros((num_c, 3), dtype=np.float32)
    ca = np.zeros(num_c, dtype=np.float32)
    np.add.at(cv, inv, v)
    np.add.at(ca, inv, crease)
    cv /= counts[:, None]
    ca /= counts

    df = inv[f]
    keep = (df[:, 0] != df[:, 1]) & (df[:, 1] != df[:, 2]) & (df[:, 0] != df[:, 2])
    df = df[keep]
    orig_keep = f[keep]

    # Accumulate original face normals per collapsed triangle to preserve true winding
    orig_fn = np.cross(
        v[orig_keep[:, 1]] - v[orig_keep[:, 0]],
        v[orig_keep[:, 2]] - v[orig_keep[:, 0]],
    )
    sorted_df = np.sort(df, axis=1)
    _, uniq_idx = np.unique(sorted_df, axis=0, return_index=True)
    df = df[uniq_idx]
    ref_fn = orig_fn[uniq_idx]

    dec_fn = np.cross(cv[df[:, 1]] - cv[df[:, 0]], cv[df[:, 2]] - cv[df[:, 0]])
    flip = np.sum(dec_fn * ref_fn, axis=1) < 0
    df[flip] = df[flip][:, [0, 2, 1]]

    # Remove near-degenerate slivers
    area2 = np.linalg.norm(dec_fn, axis=1)
    df = df[area2 > 1e-3]

    # Compact unused vertices
    used, new_idx = np.unique(df.ravel(), return_inverse=True)
    cv = cv[used]
    ca = ca[used]
    df = new_idx.reshape(-1, 3)
    return cv, ca, df


def build_pial_json(archive_path: Path = DEFAULT_ARCHIVE, output_path: Path = OUTPUT_JSON, cell_mm: float = 6.2) -> Path:
    with tarfile.open(archive_path, "r:bz2") as tf:
        vl, fl = load_obj_from_tar(tf, "pial_Full_obj/lh.pial.obj")
        vr, fr = load_obj_from_tar(tf, "pial_Full_obj/rh.pial.obj")

    cvl, cal, dfl = decimate_hemisphere(vl, fl, cell_mm=cell_mm)
    cvr, car, dfr = decimate_hemisphere(vr, fr, cell_mm=cell_mm)

    verts_ras = np.vstack([cvl, cvr])
    ao_all = np.concatenate([cal, car])
    faces_all = np.vstack([dfl, dfr + len(cvl)])

    # Map FreeSurfer RAS [X_right, Y_anterior, Z_superior] -> Canvas space [X_right, -Z_sup, Y_ant]
    verts_canvas = np.column_stack([verts_ras[:, 0], -verts_ras[:, 2], verts_ras[:, 1]])

    # Center bounding box & normalize scale (~[-0.95, 0.95] along anterior-posterior axis)
    vmin = verts_canvas.min(axis=0)
    vmax = verts_canvas.max(axis=0)
    center = np.array([0.0, (vmin[1] + vmax[1]) * 0.5 + 4.0, (vmin[2] + vmax[2]) * 0.5], dtype=np.float32)
    span = float(np.max(vmax - vmin)) * 0.5
    verts_norm = (verts_canvas - center) / span

    scale = 1000
    payload = {
        "source": "FreeSurfer Real Human Pial Surface (lh.pial + rh.pial)",
        "scale": scale,
        "vertex_count": int(len(verts_norm)),
        "triangle_count": int(len(faces_all)),
        "verts": np.round(verts_norm * scale).astype(np.int32).ravel().tolist(),
        "ao": np.round(ao_all * 100).astype(np.int32).tolist(),
        "faces": faces_all.astype(np.int32).ravel().tolist(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    print(
        f"Built {output_path} ({output_path.stat().st_size / 1024:.1f} KB): "
        f"{payload['vertex_count']} verts, {payload['triangle_count']} tris | "
        f"norm bounds min={verts_norm.min(axis=0).round(3)} max={verts_norm.max(axis=0).round(3)}"
    )
    return output_path


if __name__ == "__main__":
    arch = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ARCHIVE
    build_pial_json(arch)
