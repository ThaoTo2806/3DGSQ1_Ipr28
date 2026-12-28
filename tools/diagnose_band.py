#!/usr/bin/env python3
"""E8.01 / RQ1: spectral-band (Gabor) and near-field diagnostics on a frozen Kerbl 3DGS model.

The question this script answers
--------------------------------
Do two dimensionless quantities derived from first principles explain which
Gaussians harm held-out views better than the heuristic footprint features
used so far (projected area: AP 0.379 in E3.02b, ray mass: AP 0.586 in E3.02c)?

1. Spectral extrapolation (Heisenberg-Gabor view).
   Camera k samples Gaussian i at nu_ki = fx_k / z_ki pixels per scene unit.
   Over the TRAINING cameras that rasterize i, the observed band is
   [nu_min_i, nu_max_i]. A held-out camera r extrapolates when nu_r leaves it:
       e_up   = max(ln(nu_r / nu_max), 0)   (seen closer than ever in training)
       e_down = max(ln(nu_min / nu_r), 0)   (seen farther than ever in training)
   Mip-Splatting only keeps nu_max; e_down is the two-sided extension.

2. Near-field number (Fresnel-like validity of the EWA affine projection).
       N_max = 3 * sigma_max / z      N_z = 3 * sigma_z / z
   The local affine Jacobian of EWA splatting is accurate when N << 1.

Protocol
--------
* Frozen 30K model, 519 training and 75 validation cameras. Test images are never read.
* Labels: exact signed contributions from E2.04b (48,506 Gaussian-view pairs).
  harmful = delta_psnr > --harm-threshold (default 0.01 dB, as in E3.02b).
* Visibility in training cameras replicates the Kerbl CUDA preprocessing:
  near cut z > 0.2, EWA covariance with 1.3*tan(fov) clamping and +0.3 dilation,
  radius = ceil(3 * sqrt(lambda_max)), at least one 16x16 tile touched.
  Occlusion is not modelled (no transmittance), which is stated in the summary.
* Leave-one-altitude-out (LOAO) logistic models, cluster bootstrap over
  validation images, calibration (ECE) and harm-mass capture.

Decision rule (fixed before running)
------------------------------------
GO       : AP_LOAO(theory) > 0.586 and the bootstrap 95% CI of
           AP(theory) - AP(heuristic) lies above 0.
PARTIAL  : theory+heuristic beats heuristic with CI above 0, but theory alone
           does not reach the GO rule. Theory adds information but does not replace it.
NO-GO    : otherwise.

Usage on Kaggle (repository cloned to /kaggle/working/3DGSQ1_Ipr28)
------------------------------------------------------------------
    !python /kaggle/working/3DGSQ1_Ipr28/tools/diagnose_band.py \
        --out /kaggle/working/3dgs_research/4px_zeit/E8/E8_01_band_diagnostic

All inputs are discovered automatically. Pass --ply, --labels or --poses to override.
Run `python tools/diagnose_band.py --selftest` to check the metric code.

Dependencies: numpy, pandas. matplotlib is optional and is used only for figures.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Constants fixed by the frozen protocol
# ----------------------------------------------------------------------------

GROUPS = ["55m", "110m", "160m", "200m", "257m", "350m", "450m"]
EXPECTED_TRAIN = 519
EXPECTED_VAL = 75
EXPECTED_PAIRS = 48506
EXPECTED_GAUSSIANS = 2619486

REF_AP_AREA = 0.379406      # E3.02b geom_projected_area at 0.01 dB
REF_AP_RAYMASS = 0.585798   # E3.02c ray_mass at 0.01 dB

FX_NORMALIZED_DEFAULT = 0.853690  # E3.01a: fx / width = 3278.170762 / 3840
ORIG_WIDTH, ORIG_HEIGHT = 3840, 2160
NEAR_Z = 0.2                      # Kerbl in_frustum cut
BLOCK = 16                        # rasterizer tile size
EPS = 1e-12

SEARCH_ROOTS = [
    Path("/kaggle/working"),
    Path("/kaggle/input"),
    Path(__file__).resolve().parents[1],
]

# Direction of each single feature, fixed a priori: +1 means "larger is more harmful".
THEORY_FEATURES = {
    "e_up": +1,
    "e_down": +1,
    "e_band": +1,
    "e_up_p95": +1,
    "N_max": +1,
    "N_z": +1,
    "camera_plane_crossing": +1,
    "no_train_support": +1,
}
HEURISTIC_FEATURES = {
    "radius_ratio": +1,
    "geom_projected_area": +1,
    "opacity": +1,
    "scale_max": +1,
    "inverse_depth": +1,
    "taylor_shift_px": +1,
    "scale_extrapolation": +1,
}

# Logistic model inputs. Opacity is a property of the Gaussian, not a footprint
# heuristic, so both models receive it.
MODEL_SPECS = {
    "theory": ["e_up_c", "e_down_c", "no_train_support", "log_N_max",
               "log_N_z", "camera_plane_crossing", "logit_opacity"],
    "heuristic": ["log_radius_ratio", "log_area", "log_inverse_depth",
                  "log_scale_max", "logit_opacity"],
}
MODEL_SPECS["theory+heuristic"] = sorted(set(MODEL_SPECS["theory"]) | set(MODEL_SPECS["heuristic"]))


# ----------------------------------------------------------------------------
# Metrics (numpy only, verified by --selftest)
# ----------------------------------------------------------------------------

def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks starting at 1, ties shared."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    boundaries = np.flatnonzero(np.diff(xs)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(x)]))
    avg = (starts + ends + 1) / 2.0
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=bool)
    p, n = int(y.sum()), int((~y).sum())
    if p == 0 or n == 0:
        return float("nan")
    r = _rankdata(np.asarray(s, dtype=np.float64))
    return float((r[y].sum() - p * (p + 1) / 2.0) / (p * n))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Step-wise AP with tied scores grouped, matching sklearn.average_precision_score."""
    y = np.asarray(y, dtype=bool)
    p = int(y.sum())
    if p == 0:
        return float("nan")
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    last = np.concatenate((np.flatnonzero(np.diff(ss)), [len(ss) - 1]))
    tp = np.cumsum(ys)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / p
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def expected_calibration_error(y: np.ndarray, prob: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - prob[m].mean())
    return float(ece)


def harm_capture(score: np.ndarray, harm_mass: np.ndarray, fractions=(0.01, 0.02, 0.05, 0.10)) -> dict:
    order = np.argsort(-score, kind="mergesort")
    total = harm_mass.sum()
    out = {}
    for f in fractions:
        k = max(1, int(round(f * len(score))))
        out[f"capture_top{int(f * 100)}pct"] = float(harm_mass[order[:k]].sum() / total) if total > 0 else float("nan")
    return out


# ----------------------------------------------------------------------------
# Logistic regression (Newton / IRLS with L2), numpy only
# ----------------------------------------------------------------------------

class Logistic:
    def __init__(self, l2: float = 1e-2, iters: int = 50):
        self.l2, self.iters = l2, iters

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Logistic":
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        w = np.zeros(Z.shape[1])
        reg = np.full(Z.shape[1], self.l2)
        reg[0] = 0.0
        for _ in range(self.iters):
            p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -35, 35)))
            g = Z.T @ (p - y) + reg * w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg) + 1e-9 * np.eye(len(w))
            step = np.linalg.solve(H, g)
            w -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        self.w = w
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        return 1.0 / (1.0 + np.exp(-np.clip(Z @ self.w, -35, 35)))


# ----------------------------------------------------------------------------
# Input discovery (files or members of the archived ZIPs in cells/)
# ----------------------------------------------------------------------------

class Source:
    """A file on disk or a member of a ZIP archive."""

    def __init__(self, path: Path, member: str | None = None):
        self.path, self.member = Path(path), member

    def open(self):
        if self.member is None:
            return open(self.path, "rb")
        return zipfile.ZipFile(self.path).open(self.member)

    def read_csv(self, **kw) -> pd.DataFrame:
        with self.open() as f:
            return pd.read_csv(io.BytesIO(f.read()) if self.member else f, **kw)

    def sha256(self) -> str:
        h = hashlib.sha256()
        with self.open() as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
        return h.hexdigest()

    def __str__(self) -> str:
        return f"{self.path}::{self.member}" if self.member else str(self.path)


def _existing_roots() -> list[Path]:
    return [r for r in SEARCH_ROOTS if r.is_dir()]


def find_source(filename: str, zip_names: list[str], must_contain: str | None = None) -> Source:
    for root in _existing_roots():
        hits = sorted(p for p in root.rglob(filename) if p.is_file()
                      and (must_contain is None or must_contain in str(p)))
        if hits:
            return Source(min(hits, key=lambda p: len(p.parts)))
    for root in _existing_roots():
        for zname in zip_names:
            for zpath in sorted(root.rglob(zname)):
                with zipfile.ZipFile(zpath) as z:
                    members = [m for m in z.namelist() if m.endswith("/" + filename) or m == filename]
                if members:
                    return Source(zpath, sorted(members, key=len)[0])
    raise FileNotFoundError(
        f"Could not find {filename}. Searched {', '.join(map(str, _existing_roots()))} "
        f"and ZIPs {zip_names}. Pass the path explicitly.")


def find_ply() -> Source:
    for root in _existing_roots():
        hits = sorted(p for p in root.rglob("point_cloud.ply") if "iteration_30000" in str(p))
        if len(hits) == 1:
            return Source(hits[0])
        if len(hits) > 1:
            listing = "\n  ".join(map(str, hits))
            raise RuntimeError(f"Several 30K PLY files found; pass --ply:\n  {listing}")
    raise FileNotFoundError("Could not find point_cloud.ply under iteration_30000. "
                            "Add the Kaggle dataset 4px-zeit-e0-e1-models or pass --ply.")


# ----------------------------------------------------------------------------
# Gaussian loading
# ----------------------------------------------------------------------------

_PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
              "uchar": "u1", "uint8": "u1", "int": "<i4", "int32": "<i4", "uint": "<u4"}


def read_ply_rows(path: Path, ids: np.ndarray) -> tuple[dict, int]:
    """Read selected vertex rows of a binary little-endian PLY without loading it all."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("PLY header has no end_header")
            line = line.decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        offset = f.tell()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError("Only binary_little_endian PLY is supported")
    n, fields, in_vertex = None, [], False
    for line in header:
        if line.startswith("element "):
            in_vertex = line.startswith("element vertex ")
            if in_vertex:
                n = int(line.split()[-1])
            elif n is not None and fields:
                break
        elif in_vertex and line.startswith("property "):
            _, typ, name = line.split()
            fields.append((name, _PLY_TYPES[typ]))
    mm = np.memmap(path, dtype=np.dtype(fields), mode="r", offset=offset, shape=(n,))
    rows = np.asarray(mm[ids])
    return {name: rows[name].astype(np.float64) for name, _ in fields}, n


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """(w, x, y, z) -> rotation matrices, identical to utils.general_utils.build_rotation."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    r, x, y, z = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - r * z)
    R[:, 0, 2] = 2 * (x * z + r * y)
    R[:, 1, 0] = 2 * (x * y + r * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - r * x)
    R[:, 2, 0] = 2 * (x * z - r * y)
    R[:, 2, 1] = 2 * (y * z + r * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def load_gaussians(args, ids: np.ndarray) -> dict:
    if args.gaussians_csv:
        # Testing path only: activated parameters in a CSV indexed by gaussian_id.
        df = pd.read_csv(args.gaussians_csv).set_index("gaussian_id").loc[ids]
        scales = df[["scale_x", "scale_y", "scale_z"]].to_numpy(np.float64)
        if {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(df.columns):
            rot = df[["rot_0", "rot_1", "rot_2", "rot_3"]].to_numpy(np.float64)
        else:
            rot = np.tile([1.0, 0.0, 0.0, 0.0], (len(ids), 1))
        g = {"xyz": df[["x", "y", "z"]].to_numpy(np.float64), "scales": scales,
             "R": quat_to_rot(rot), "opacity": df["opacity"].to_numpy(np.float64),
             "source": f"CSV (approximate) {args.gaussians_csv}", "n_total": None}
    else:
        src = Source(Path(args.ply)) if args.ply else find_ply()
        rows, n_total = read_ply_rows(src.path, ids)
        g = {"xyz": np.column_stack([rows["x"], rows["y"], rows["z"]]),
             "scales": np.exp(np.column_stack([rows[f"scale_{k}"] for k in range(3)])),
             "R": quat_to_rot(np.column_stack([rows[f"rot_{k}"] for k in range(4)])),
             "opacity": 1.0 / (1.0 + np.exp(-rows["opacity"])),
             "source": str(src), "n_total": n_total}
    L = g["R"] * g["scales"][:, None, :]
    g["cov"] = L @ np.swapaxes(L, 1, 2)
    return g


# ----------------------------------------------------------------------------
# Cameras
# ----------------------------------------------------------------------------

def colmap_rotation(qw, qx, qy, qz) -> np.ndarray:
    """COLMAP world-to-camera rotation from a (w, x, y, z) quaternion."""
    return quat_to_rot(np.column_stack([qw, qx, qy, qz]))


class Cameras:
    def __init__(self, poses: pd.DataFrame, fx: float, fy: float, width: int, height: int):
        self.names = poses["image"].tolist()
        self.groups = poses["group"].astype(str).tolist()
        self.R = colmap_rotation(*(poses[c].to_numpy(np.float64) for c in ("qw", "qx", "qy", "qz")))
        self.t = poses[["tx", "ty", "tz"]].to_numpy(np.float64)
        self.fx, self.fy, self.W, self.H = fx, fy, width, height
        self.tan_fovx = width / (2.0 * fx)
        self.tan_fovy = height / (2.0 * fy)
        self.index = {n: i for i, n in enumerate(self.names)}

    def project(self, k: int, xyz: np.ndarray, cov: np.ndarray) -> dict:
        """Replicate Kerbl preprocessCUDA for camera k (no SH, no colour)."""
        Rc, tc = self.R[k], self.t[k]
        p = xyz @ Rc.T + tc
        x, y, z = p.T
        zs = np.where(np.abs(z) > EPS, z, EPS)
        cov_cam = Rc @ cov @ Rc.T

        limx, limy = 1.3 * self.tan_fovx, 1.3 * self.tan_fovy
        txc = np.clip(x / zs, -limx, limx) * zs
        tyc = np.clip(y / zs, -limy, limy) * zs
        J = np.zeros((len(p), 2, 3))
        J[:, 0, 0] = self.fx / zs
        J[:, 0, 2] = -self.fx * txc / zs ** 2
        J[:, 1, 1] = self.fy / zs
        J[:, 1, 2] = -self.fy * tyc / zs ** 2
        c2 = J @ cov_cam @ np.swapaxes(J, 1, 2)
        a, b, c = c2[:, 0, 0] + 0.3, c2[:, 0, 1], c2[:, 1, 1] + 0.3
        det = a * c - b * b
        mid = 0.5 * (a + c)
        lam = mid + np.sqrt(np.maximum(0.1, mid * mid - det))
        radius = np.ceil(3.0 * np.sqrt(lam))

        # ndc2Pix of the projected centre with a centred principal point.
        u = self.fx * x / zs + (self.W - 1) / 2.0
        v = self.fy * y / zs + (self.H - 1) / 2.0
        gx, gy = (self.W + BLOCK - 1) // BLOCK, (self.H + BLOCK - 1) // BLOCK

        def tile(val, grid):  # C-style truncation then clamp to [0, grid]
            return np.clip(np.trunc(val).astype(np.int64), 0, grid)

        rx0, rx1 = tile((u - radius) / BLOCK, gx), tile((u + radius + BLOCK - 1) / BLOCK, gx)
        ry0, ry1 = tile((v - radius) / BLOCK, gy), tile((v + radius + BLOCK - 1) / BLOCK, gy)
        visible = (z > NEAR_Z) & (det != 0) & ((rx1 - rx0) * (ry1 - ry0) > 0)
        return {"x": x, "y": y, "z": z, "cov_cam": cov_cam, "radius": radius,
                "visible": visible, "u": u, "v": v}


def resolve_intrinsics(args) -> tuple[float, float, int, int, str]:
    W = args.render_width
    H = int(round(ORIG_HEIGHT * W / ORIG_WIDTH))
    if args.fx_render:
        return args.fx_render, args.fx_render, W, H, "--fx-render"
    fxn = args.fx_normalized or FX_NORMALIZED_DEFAULT
    origin = "--fx-normalized" if args.fx_normalized else "E3.01a shared intrinsics (fx/width = 0.853690)"
    fx = fxn * W
    return fx, fx, W, H, origin


# ----------------------------------------------------------------------------
# Feature computation
# ----------------------------------------------------------------------------

def training_band(train: Cameras, g: dict) -> pd.DataFrame:
    n = len(g["xyz"])
    nu = np.full((len(train.names), n), np.nan)
    radius = np.full((len(train.names), n), np.nan)
    for k in range(len(train.names)):
        pr = train.project(k, g["xyz"], g["cov"])
        m = pr["visible"]
        nu[k, m] = train.fx / pr["z"][m]
        radius[k, m] = pr["radius"][m]
    support = np.isfinite(nu)
    groups = np.array(train.groups)
    n_groups = np.array([len(set(groups[support[:, j]])) for j in range(n)])
    with np.errstate(all="ignore"):
        band = pd.DataFrame({
            "nu_min": np.nanmin(nu, axis=0), "nu_max": np.nanmax(nu, axis=0),
            "nu_p05": np.nanpercentile(nu, 5, axis=0), "nu_p95": np.nanpercentile(nu, 95, axis=0),
            "train_radius_max": np.nanmax(radius, axis=0),
            "n_train_support": support.sum(0), "n_train_groups": n_groups,
        })
    return band


def pair_features(labels: pd.DataFrame, val: Cameras, g: dict, gidx: np.ndarray,
                  band: pd.DataFrame, width: int) -> pd.DataFrame:
    out = []
    for name, sub in labels.groupby("image", sort=False):
        k = val.index[name]
        j = gidx[sub.index.to_numpy()]
        pr = val.project(k, g["xyz"][j], g["cov"][j])
        z = pr["z"]
        zs = np.maximum(z, EPS)
        cc = pr["cov_cam"]
        sigma_z = np.sqrt(np.maximum(cc[:, 2, 2], 0.0))
        sigma_max = g["scales"][j].max(1)
        b = band.iloc[j]
        nu_r = val.fx / zs
        support = b["n_train_support"].to_numpy() > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            e_signed = np.log(nu_r / b["nu_max"].to_numpy())
            e_down_raw = np.log(b["nu_min"].to_numpy() / nu_r)
            e_up_p95 = np.log(nu_r / b["nu_p95"].to_numpy())

        # E3.02b reference features, recomputed with the same formulas.
        x, y = pr["x"], pr["y"]
        Rc, tc = val.R[k], val.t[k]
        centre = -Rc.T @ tc
        dist = np.linalg.norm(g["xyz"][j] - centre, axis=1)
        d_world = (g["xyz"][j] - centre) / np.maximum(dist, EPS)[:, None]
        d_local = np.einsum("nji,nj->ni", g["R"][j], d_world)
        s = g["scales"][j]
        area = np.prod(s, 1) * np.linalg.norm(d_local / np.maximum(s, EPS), axis=1) / np.maximum(dist, EPS) ** 2
        tdu = val.fx * (x * cc[:, 2, 2] / zs ** 3 - cc[:, 0, 2] / zs ** 2)
        tdv = val.fy * (y * cc[:, 2, 2] / zs ** 3 - cc[:, 1, 2] / zs ** 2)

        out.append(pd.DataFrame({
            "row": sub.index.to_numpy(),
            "z_val": z, "radius_px_recomputed": pr["radius"], "visible_recomputed": pr["visible"],
            "nu_val": nu_r, "e_signed": e_signed,
            "e_up": np.where(support, np.maximum(e_signed, 0), np.nan),
            "e_down": np.where(support, np.maximum(e_down_raw, 0), np.nan),
            "e_up_p95": np.where(support, np.maximum(e_up_p95, 0), np.nan),
            "N_max": 3.0 * sigma_max / zs, "N_z": 3.0 * sigma_z / zs,
            "camera_plane_crossing": (z - 3.0 * sigma_z <= 0).astype(float),
            "near_plane_crossing": (z - 3.0 * sigma_z <= NEAR_Z).astype(float),
            "no_train_support": (~support).astype(float),
            "n_train_support": b["n_train_support"].to_numpy(),
            "n_train_groups": b["n_train_groups"].to_numpy(),
            "geom_projected_area": area,
            "taylor_shift_px": np.hypot(tdu, tdv),
            "scale_extrapolation": pr["radius"] / b["train_radius_max"].to_numpy(),
            "opacity_ply": g["opacity"][j], "scale_max_ply": sigma_max,
        }))
    feats = pd.concat(out).set_index("row").sort_index()
    df = labels.join(feats)

    # Unsupported Gaussians are maximally extrapolated: rank them above every supported one.
    for col in ("e_up", "e_down", "e_up_p95"):
        top = np.nanmax(df[col].to_numpy()) if df[col].notna().any() else 0.0
        df[col] = df[col].fillna(top + 1.0)
    df["e_band"] = df["e_up"] + df["e_down"]
    df["inverse_depth"] = 1.0 / np.maximum(df["depth"], EPS)
    df["scale_extrapolation"] = df["scale_extrapolation"].fillna(df["scale_extrapolation"].max() + 1.0)

    # Transformed model inputs.
    df["e_up_c"] = np.minimum(df["e_up"], 10.0)
    df["e_down_c"] = np.minimum(df["e_down"], 10.0)
    df["log_N_max"] = np.log(df["N_max"] + 1e-6)
    df["log_N_z"] = np.log(df["N_z"] + 1e-6)
    op = np.clip(df["opacity"].to_numpy(np.float64), 1e-6, 1 - 1e-6)
    df["logit_opacity"] = np.log(op / (1 - op))
    df["log_radius_ratio"] = np.log(df["radius_ratio"] + 1e-6)
    df["log_area"] = np.log(df["geom_projected_area"] + 1e-12)
    df["log_inverse_depth"] = np.log(df["inverse_depth"])
    df["log_scale_max"] = np.log(df["scale_max"] + 1e-9)
    return df


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------

def single_feature_table(df: pd.DataFrame, y: np.ndarray, harm_mass: np.ndarray, task: str) -> pd.DataFrame:
    rows = []
    for family, feats in (("theory", THEORY_FEATURES), ("heuristic", HEURISTIC_FEATURES)):
        for f, sign in feats.items():
            s = sign * df[f].to_numpy(np.float64)
            rows.append({"task": task, "family": family, "feature": f,
                         "AUROC": auroc(y, s), "AP": average_precision(y, s),
                         "prevalence": float(y.mean()), **harm_capture(s, harm_mass)})
    return pd.DataFrame(rows).sort_values("AP", ascending=False)


def loao_predictions(df: pd.DataFrame, y: np.ndarray, cols: list[str]) -> np.ndarray:
    X = df[cols].to_numpy(np.float64)
    groups = df["group"].to_numpy()
    prob = np.full(len(df), np.nan)
    for g in GROUPS:
        test = groups == g
        if not test.any():
            continue
        train = ~test
        if y[train].sum() == 0:
            prob[test] = y[train].mean()
            continue
        prob[test] = Logistic().fit(X[train], y[train].astype(float)).predict(X[test])
    return prob


def cluster_bootstrap(y, preds: dict, images: np.ndarray, B: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    uniq = np.unique(images)
    members = {im: np.flatnonzero(images == im) for im in uniq}
    names = list(preds)
    rows = []
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[im] for im in pick])
        if y[idx].sum() == 0:
            continue
        rows.append({n: average_precision(y[idx], preds[n][idx]) for n in names}
                    | {f"AUROC_{n}": auroc(y[idx], preds[n][idx]) for n in names})
    return pd.DataFrame(rows)


def ci(values: pd.Series) -> tuple[float, float]:
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def make_figures(df, y, preds, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib unavailable: figures skipped")
        return
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for name, p in preds.items():
        order = np.argsort(-p)
        tp = np.cumsum(y[order])
        ax[0].plot(tp / y.sum(), tp / np.arange(1, len(y) + 1),
                   label=f"{name} (AP {average_precision(y, p):.3f})")
    ax[0].axhline(y.mean(), color="grey", ls=":", label="prevalence")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="A. LOAO precision-recall")
    ax[0].legend(fontsize=8)
    p = preds["theory"]
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
    obs = [y[idx == b].mean() if (idx == b).any() else np.nan for b in range(10)]
    mean_p = [p[idx == b].mean() if (idx == b).any() else np.nan for b in range(10)]
    ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    ax[1].plot(mean_p, obs, "o-")
    ax[1].set(xlabel="Predicted", ylabel="Observed", title="B. Reliability (theory, LOAO)")
    sc = ax[2].scatter(df["e_signed"].clip(-4, 4), df["delta_psnr"].clip(-0.5, 2), s=3,
                       c=np.log10(df["N_z"] + 1e-4), cmap="viridis")
    ax[2].axvline(0, color="k", lw=1)
    ax[2].set(xlabel="ln(nu_val / nu_max)", ylabel="delta PSNR when removed (dB)",
              title="C. Spectral extrapolation vs harm")
    fig.colorbar(sc, ax=ax[2], label="log10 N_z")
    fig.tight_layout()
    fig.savefig(out / "E8_01_figures.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def run(args) -> int:
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checks: dict[str, bool] = {}

    def check(name: str, cond: bool, fatal: bool = True):
        checks[name] = bool(cond)
        print(f"  {name:48s}: {'PASS' if cond else ('FAIL' if fatal else 'WARN')}")
        if fatal and not cond:
            raise AssertionError(f"Integrity check failed: {name}")

    print("=" * 78)
    print("E8.01 / RQ1: spectral band and near-field diagnostics (frozen Kerbl 30K)")
    print("=" * 78)

    zips = ["4px_zeit_E2_results_v1.zip", "4px_zeit_CRGS_E700_E708.zip"]
    lab_src = Source(Path(args.labels)) if args.labels else find_source("E2_04b_full_contributions.csv", zips)
    pose_src = Source(Path(args.poses)) if args.poses else find_source("E2_01a_train_val_poses.csv", zips)
    print("Labels :", lab_src)
    print("Poses  :", pose_src)

    labels = lab_src.read_csv()
    poses = pose_src.read_csv()
    poses["split"] = poses["split"].astype(str).str.lower().replace({"validation": "val", "training": "train"})
    n_test_rows = int((~poses["split"].isin(["train", "val"])).sum())
    poses = poses[poses["split"].isin(["train", "val"])].reset_index(drop=True)
    train_poses = poses[poses["split"] == "train"].reset_index(drop=True)
    val_poses = poses[poses["split"] == "val"].reset_index(drop=True)

    print("\nIntegrity checks")
    check("pose rows other than train/val ignored", True)
    check(f"training cameras = {EXPECTED_TRAIN}", len(train_poses) == EXPECTED_TRAIN, not args.relaxed)
    check(f"validation cameras = {EXPECTED_VAL}", len(val_poses) == EXPECTED_VAL, not args.relaxed)
    check("train and validation disjoint", set(train_poses["image"]).isdisjoint(val_poses["image"]))
    check(f"label pairs = {EXPECTED_PAIRS}", len(labels) == EXPECTED_PAIRS, not args.relaxed)
    check("label images are validation cameras", set(labels["image"]) <= set(val_poses["image"]))
    check("no duplicate Gaussian-view pairs", not labels.duplicated(["image", "gaussian_id"]).any())

    ids = np.sort(labels["gaussian_id"].unique().astype(np.int64))
    gidx = np.searchsorted(ids, labels["gaussian_id"].to_numpy(np.int64))
    g = load_gaussians(args, ids)
    print("Gaussians:", g["source"])
    if g["n_total"] is not None:
        check(f"model holds {EXPECTED_GAUSSIANS:,} Gaussians", g["n_total"] == EXPECTED_GAUSSIANS, not args.relaxed)
    check("finite Gaussian parameters", np.isfinite(g["xyz"]).all() and np.isfinite(g["cov"]).all())

    fx, fy, W, H, fx_origin = resolve_intrinsics(args)
    print(f"Intrinsics: fx = fy = {fx:.4f} px at {W}x{H} ({fx_origin})")
    train = Cameras(train_poses, fx, fy, W, H)
    val = Cameras(val_poses, fx, fy, W, H)

    print("\nObserved spectral band over training cameras ...")
    band = training_band(train, g)
    band.insert(0, "gaussian_id", ids)
    band.to_csv(out / "E8_01_gaussian_band.csv", index=False)

    print("Validation pair features ...")
    df = pair_features(labels, val, g, gidx, band, W)

    # Reproduction checks against the E2 measurements.
    depth_err = np.abs(df["z_val"] - df["depth"])
    check("camera depth matches E2 (median |dz| < 1e-3)", float(depth_err.median()) < 1e-3)
    op_err = np.abs(df["opacity_ply"] - df["opacity"])
    check("opacity matches E2 (max error < 1e-4)", float(op_err.max()) < 1e-4, g["n_total"] is not None)
    radius_match = float(np.mean(np.abs(df["radius_px_recomputed"] - df["radius_ratio"] * W) < 0.5))
    check("Kerbl radius reproduced on >= 99% pairs", radius_match >= 0.99, False)
    check("all labelled pairs rasterized", bool(df["visible_recomputed"].all()), False)

    thr = args.harm_threshold
    y = (df["delta_psnr"] > thr).to_numpy()
    harm_mass = np.maximum(df["delta_psnr"].to_numpy(np.float64), 0.0)
    images = df["image"].to_numpy()
    print(f"\nHarmful pairs (delta PSNR > {thr} dB): {int(y.sum())} / {len(y)} ({100 * y.mean():.2f}%)")

    # --- Task A: harm detection over all pairs --------------------------------
    single = single_feature_table(df, y, harm_mass, "harm_detection")
    area_ap = float(single.loc[single["feature"] == "geom_projected_area", "AP"].iloc[0])
    check(f"E3.02b area AP reproduced ({area_ap:.3f} vs {REF_AP_AREA:.3f}, |d| < 0.02)",
          abs(area_ap - REF_AP_AREA) < 0.02, False)

    preds = {name: loao_predictions(df, y, cols) for name, cols in MODEL_SPECS.items()}
    model_rows = []
    for name, p in preds.items():
        model_rows.append({"model": name, "features": " ".join(MODEL_SPECS[name]),
                           "AUROC_LOAO": auroc(y, p), "AP_LOAO": average_precision(y, p),
                           "ECE": expected_calibration_error(y.astype(float), p), **harm_capture(p, harm_mass)})
    models = pd.DataFrame(model_rows)

    group_rows = []
    for gname in GROUPS:
        m = df["group"].to_numpy() == gname
        if not m.any():
            continue
        row = {"group": gname, "pairs": int(m.sum()), "harmful": int(y[m].sum())}
        for name, p in preds.items():
            row[f"AP_{name}"] = average_precision(y[m], p[m])
            row[f"AUROC_{name}"] = auroc(y[m], p[m])
        group_rows.append(row)
    per_group = pd.DataFrame(group_rows)

    print(f"Cluster bootstrap over {len(np.unique(images))} validation images, B = {args.bootstrap} ...")
    boot = cluster_bootstrap(y, preds, images, args.bootstrap, args.seed)
    boot["theory_minus_heuristic"] = boot["theory"] - boot["heuristic"]
    boot["combined_minus_heuristic"] = boot["theory+heuristic"] - boot["heuristic"]

    # --- Task B: harmful versus useful (|delta| > thr) ------------------------
    m_b = (df["delta_psnr"].abs() > thr).to_numpy()
    df_b, y_b = df[m_b].reset_index(drop=True), y[m_b]
    single_b = single_feature_table(df_b, y_b, harm_mass[m_b], "harmful_vs_useful")
    models_b = pd.DataFrame([{
        "model": name, "AUROC_LOAO": auroc(y_b, p), "AP_LOAO": average_precision(y_b, p)}
        for name, p in ((n, loao_predictions(df_b, y_b, c)) for n, c in MODEL_SPECS.items())])

    # --- Decision -------------------------------------------------------------
    ap_t = float(models.loc[models["model"] == "theory", "AP_LOAO"].iloc[0])
    ap_h = float(models.loc[models["model"] == "heuristic", "AP_LOAO"].iloc[0])
    ap_c = float(models.loc[models["model"] == "theory+heuristic", "AP_LOAO"].iloc[0])
    ci_th = ci(boot["theory_minus_heuristic"])
    ci_ch = ci(boot["combined_minus_heuristic"])
    if ap_t > REF_AP_RAYMASS and ci_th[0] > 0:
        verdict = "GO"
    elif ci_ch[0] > 0:
        verdict = "PARTIAL"
    else:
        verdict = "NO-GO"

    # --- Save -----------------------------------------------------------------
    keep = ["image", "group", "gaussian_id", "delta_psnr", "opacity", "radius_ratio", "depth",
            "e_signed", "e_up", "e_down", "e_band", "e_up_p95", "N_max", "N_z",
            "camera_plane_crossing", "near_plane_crossing", "no_train_support",
            "n_train_support", "n_train_groups", "geom_projected_area", "taylor_shift_px",
            "scale_extrapolation", "z_val", "radius_px_recomputed"]
    pf = df[keep].copy()
    for name, p in preds.items():
        pf[f"p_{name}"] = p
    pf.to_csv(out / "E8_01_pair_features.csv.gz", index=False)
    pd.concat([single, single_b]).to_csv(out / "E8_01_single_features.csv", index=False)
    models.assign(task="harm_detection").to_csv(out / "E8_01_loao_models.csv", index=False)
    models_b.assign(task="harmful_vs_useful").to_csv(out / "E8_01_loao_models_harmful_vs_useful.csv", index=False)
    per_group.to_csv(out / "E8_01_loao_per_group.csv", index=False)
    boot.to_csv(out / "E8_01_bootstrap.csv", index=False)
    make_figures(df, y.astype(float), preds, out)

    summary = {
        "experiment": "E8.01 RQ1 spectral band and near-field diagnostics",
        "inputs": {"labels": str(lab_src), "labels_sha256": lab_src.sha256(),
                   "poses": str(pose_src), "poses_sha256": pose_src.sha256(),
                   "gaussians": g["source"]},
        "protocol": {"harm_threshold_db": thr, "near_z": NEAR_Z, "render_width": W,
                     "render_height": H, "fx_render": fx, "fx_origin": fx_origin,
                     "cv": "leave-one-altitude-group-out", "bootstrap": args.bootstrap,
                     "seed": args.seed, "occlusion_modelled": False,
                     "test_images_used": 0, "pose_rows_ignored": n_test_rows},
        "counts": {"pairs": int(len(df)), "harmful": int(y.sum()),
                   "gaussians": int(len(ids)), "unsupported_gaussians": int((band["n_train_support"] == 0).sum())},
        "references": {"AP_area_E302b": REF_AP_AREA, "AP_ray_mass_E302c": REF_AP_RAYMASS,
                       "AP_area_reproduced": area_ap},
        "harm_detection": {"AP_theory": ap_t, "AP_heuristic": ap_h, "AP_theory+heuristic": ap_c,
                           "CI95_AP_theory_minus_heuristic": ci_th,
                           "CI95_AP_combined_minus_heuristic": ci_ch,
                           "best_single_feature": single.iloc[0][["feature", "AP", "AUROC"]].to_dict()},
        "verdict": verdict,
        "checks": checks,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out / "E8_01_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    pd.set_option("display.width", 200)
    print("\n=== SINGLE FEATURES: harm detection (direction fixed a priori) ===")
    print(single[["family", "feature", "AUROC", "AP", "capture_top2pct"]].round(4).to_string(index=False))
    print("\n=== LOAO MODELS: harm detection ===")
    print(models.drop(columns="features").round(4).to_string(index=False))
    print("\n=== LOAO per altitude group ===")
    print(per_group.round(3).to_string(index=False))
    print("\n=== LOAO MODELS: harmful vs useful ===")
    print(models_b.round(4).to_string(index=False))
    print("\n" + "=" * 78)
    print(f"AP theory {ap_t:.4f} | heuristic {ap_h:.4f} | combined {ap_c:.4f} | ray_mass ref {REF_AP_RAYMASS:.3f}")
    print(f"95% CI AP(theory - heuristic)  : [{ci_th[0]:+.4f}, {ci_th[1]:+.4f}]")
    print(f"95% CI AP(combined - heuristic): [{ci_ch[0]:+.4f}, {ci_ch[1]:+.4f}]")
    print(f"VERDICT: {verdict}")
    print(f"Results: {out}")
    print(f"Elapsed: {time.time() - t0:.1f} s")
    print("E8.01 PASS" if all(v for k, v in checks.items()) else "E8.01 DONE WITH WARNINGS (see checks)")
    return 0


# ----------------------------------------------------------------------------
# Self-test of the metric and model code
# ----------------------------------------------------------------------------

def selftest() -> int:
    rng = np.random.default_rng(0)
    for trial in range(200):
        n = int(rng.integers(5, 60))
        y = rng.random(n) < 0.3
        if y.all() or not y.any():
            continue
        s = np.round(rng.normal(size=n), 1)  # include ties
        pos, neg = s[y], s[~y]
        brute = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
        assert abs(auroc(y, s) - brute) < 1e-12, "AUROC mismatch"
        # sklearn-style AP by explicit threshold sweep
        thr = np.unique(s)[::-1]
        prec, rec = [], []
        for t in thr:
            sel = s >= t
            prec.append(y[sel].mean())
            rec.append(y[sel].sum() / y.sum())
        rec = np.array(rec)
        ap_ref = np.sum((rec - np.concatenate(([0], rec[:-1]))) * np.array(prec))
        assert abs(average_precision(y, s) - ap_ref) < 1e-12, "AP mismatch"
    X = rng.normal(size=(4000, 3))
    w = np.array([1.5, -2.0, 0.0])
    yy = (rng.random(4000) < 1 / (1 + np.exp(-(X @ w - 1)))).astype(float)
    m = Logistic(l2=0.0).fit(X, yy)
    coef = m.w[1:] / m.sd
    assert np.allclose(coef, w, atol=0.25), f"logistic coefficients off: {coef}"
    R = quat_to_rot(np.array([[0.7071068, 0, 0, 0.7071068]]))[0]
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-6), "quaternion convention"
    print("selftest PASS")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ply", help="point_cloud.ply of the frozen 30K model")
    p.add_argument("--gaussians-csv", help="testing only: activated Gaussian parameters by gaussian_id")
    p.add_argument("--labels", help="E2_04b_full_contributions.csv")
    p.add_argument("--poses", help="E2_01a_train_val_poses.csv (train and val only)")
    p.add_argument("--out", default="E8_01_band_diagnostic")
    p.add_argument("--render-width", type=int, default=1600)
    p.add_argument("--fx-normalized", type=float, help=f"fx / width (default {FX_NORMALIZED_DEFAULT})")
    p.add_argument("--fx-render", type=float, help="focal length in render pixels, overrides --fx-normalized")
    p.add_argument("--harm-threshold", type=float, default=0.01)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--relaxed", action="store_true", help="warn instead of fail on count checks")
    p.add_argument("--selftest", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    a = parse_args()
    sys.exit(selftest() if a.selftest else run(a))
