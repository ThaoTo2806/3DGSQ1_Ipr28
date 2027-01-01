# Cell E16.03 — WHAT MAKES THE ROLLING SHUTTER MODEL WORK: three runs against "readout" of E16.02 (29.786 dB)
# GPU T4 x2 strongly preferred (one training per GPU) | validation images only, test images never opened
# Three independent runs (three accounts in parallel), all 3DGS-MCMC + affine colour with the camera moving while the photo is read out:
#   "learned"   rival idea (as in Gaussian Splatting on the Move, without inertial sensor): the velocity, turning rate and pose correction of every photo start at zero
#               and are learned from the photos together with the Gaussians. It is our version on the same base, not the official code. Readout time given (29.4 ms).
#   "reversed"  ablation: readout time with the opposite sign, poses and lens refitted for it. Must be worse if the gain of E16.02 comes from the real readout.
#   "altitude"  candidate: scene points chosen so that every pair of altitudes weighs the same, and one lens per video; readout time estimated again (one value).
ARM = "learned"      # "learned", "reversed" or "altitude"
# New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On. The only Kaggle input is 4px-zeit-images.
# Safe to rerun in the same session: finished trainings are skipped.
# The starting points are rebuilt for the cameras of each run (E16.02 started from the SfM points; they were 0.5 px off for its cameras, up to 4.5 px here).
#
# A validation photo never sets its own colour or motion: both come from its neighbours in flight time. As in the original SfM, its pose comes from its own feature points.
# Rules fixed before the run (validation, PSNR on the original photos, per-view mean over seeds 0 and 1, block interval):
#   1. "calibrating the motion on the SfM points is better than learning it from the photos" only if learned - readout is below 0 with an interval below 0.
#   2. "the gain comes from the real readout" only if reversed - readout is below 0 with an interval below 0.
#   3. "altitude" replaces "readout" only if altitude - readout is above 0 with an interval above 0.
#   Also reported: without 110 m, each altitude, SSIM, LPIPS and training views (they do not depend on the interpolated motion).
import hashlib, io, json, os, re, shutil, subprocess, sys, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import numpy as np
import pandas as pd
import torch
from PIL import Image
from plyfile import PlyData, PlyElement


METHOD, T0 = "mcmc", time.time()
if ARM not in ("learned", "reversed", "altitude"):
    raise ValueError(ARM)
WORK, TMP, DATA = Path("/kaggle/working"), Path("/tmp/e9_01"), Path("/tmp/e16_03")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E16/E16_03_{ARM}"
MODELS = WORK / f"4px_zeit_E16_03_{ARM}_models"
for p in (OUT, MODELS, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, ITERS, N_POINTS = "cuda", 1600, 900, 30000, 1398805
SMOKE = {"iterations": 900, "densify_until_iter": 650}
SEEDS = [0, 1]                                             # seed 0 is the unmodified official run
# title, repository, commit, folder of train.py, extensions to build, rasterizer module
SOURCE = {"kerbl": ("Kerbl 3DGS", "", "installed by R0.01-R0.03", "", [], "diff_gaussian_rasterization"),
          "mcmc": ("3DGS-MCMC", "https://github.com/ubc-vision/3dgs-mcmc.git", "7b4fc9f76a1c7b775f69603cb96e70f80c7e6d13",
                   ".", ["diff-gaussian-rasterization"], "diff_gaussian_rasterization"),
          "fast": ("FastGS", "https://github.com/fastgs/FastGS.git", "44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f",
                   ".", ["diff-gaussian-rasterization_fastgs", "fused-ssim"], "diff_gaussian_rasterization_fastgs")}[METHOD]
# Options of each variant, from the repositories. Everything not listed keeps the official default.
VARIANTS = {"kerbl": {"kerbl": ["--disable_viewer"]},
            "mcmc": {"mcmc": ["--cap_max", 2619486, "--init_type", "sfm"]},                                           # Kerbl seed 0 count
            "fast": {"fast": ["--densification_interval", 500, "--checkpoint_iterations", -1],                        # train_base.sh
                     "fastbig": ["--densification_interval", 100, "--highfeature_lr", 0.02, "--loss_thresh", 0.06,    # train_big.sh, "garden":
                                 "--grad_abs_thresh", 0.0003, "--checkpoint_iterations", -1]}}[METHOD]                # its setting with most Gaussians
VARIANTS = {ARM: VARIANTS["mcmc"]}
METHODS, ROUNDS = [f"{v}_s{s}" for v in VARIANTS for s in SEEDS], 20
CODE, LIB = REPO if METHOD == "kerbl" else DATA / "code" / SOURCE[3], DATA / "lib"
GROUPS = ["55m", "110m", "160m", "200m", "257m", "350m", "450m"]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()

def say(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)

# ---------------------------------------------------------------- 1. inputs
if DEV == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("Enable the GPU T4 accelerator.")
for i in range(torch.cuda.device_count()):
    free = torch.cuda.mem_get_info(i)[0] / 2**30
    if free < 14:
        raise RuntimeError(f"GPU {i} has only {free:.1f} GB free. Restart the kernel (files are kept), then run only this cell.")
if not (REPO / "gaussian_renderer/__init__.py").is_file():
    raise RuntimeError("Run R0.01, R0.02b, R0.03b and R0.03 first.")
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, cv2, matplotlib"], check=True)
for folder in (WORK, DATA):
    if shutil.disk_usage(folder).free < 8 * 2**30:
        raise RuntimeError(f"Need 8 GB free in {folder}.")

cache = WORK / "3dgs_research_cache"; cache.mkdir(exist_ok=True)
e2 = cache / "4px_zeit_E2_results_v1.zip"
E2_SHA = "7b72550f020059da12afbf37f62bdf6da7ac682e7b29ce8bfc641a5d27b5f80f"
if not e2.is_file() or sha(e2) != E2_SHA:
    urllib.request.urlretrieve("https://raw.githubusercontent.com/ThaoTo2806/3DGSQ1_Ipr28/"
                               "9eeb9a6/cells/4px_zeit_E2_results_v1.zip", e2)
if sha(e2) != E2_SHA:
    raise RuntimeError("E2 ZIP SHA256 mismatch")
with zipfile.ZipFile(e2) as z:
    name = next(m for m in z.namelist() if m.endswith("/E2_01a_train_val_poses.csv"))
    poses = pd.read_csv(io.BytesIO(z.read(name)))
poses["split"] = poses["split"].astype(str).str.lower().replace({"validation": "val", "training": "train"})
if poses["split"].value_counts().to_dict() != {"train": 519, "val": 75}:
    raise RuntimeError("Pose table must hold 519 train and 75 val views only")
poses["frame"] = poses["image"].str.extract(r"_(\d+)\.")[0].astype(int)
poses.to_csv(TMP / "poses.csv", index=False)

data_zip = WORK / "3dgs_data/4px_zeit_drive.zip"
if not data_zip.is_file():
    data_zip.parent.mkdir(parents=True, exist_ok=True)
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
    part = str(data_zip) + ".part"
    if gdown.download(id="1DX6raBnOQDOKqziHHQSeZyh9r7_j2Ch1", output=part, quiet=True) is None:
        raise RuntimeError("Drive download failed")
    Path(part).rename(data_zip)

gt_file, gt_done = TMP / "gt_uint8.npy", TMP / "gt.done"
def split_rows(rows, job):
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(job, np.array_split(np.asarray(rows), 4)))
if not gt_done.is_file():
    gt = np.lib.format.open_memmap(gt_file, mode="w+", dtype=np.uint8, shape=(len(poses), H, W, 3))
    def load(rows):
        with zipfile.ZipFile(data_zip) as z:
            for k in rows:
                raw = io.BytesIO(z.read("images/" + poses["image"].iloc[k]))
                gt[k] = np.array(Image.open(raw).convert("RGB").resize((W, H)))
    split_rows(range(len(poses)), load)
    gt.flush(); del gt
    gt_done.write_text("ok")
say(f"{len(poses)} train/val images ready")

# ---------------------------------------------------------------- 1b. refined calibration
import base64
# lens: f, cx, cy in pixels of the 4K photo, k1, k2, p1, p2 (one row, or one row per video from 55m to 450m) | readout time in seconds | pose of each image
CALIB = {
    "learned": ([[3286.112886720282, 1915.8636923444726, 1082.5747429730013, -0.017744649092068163, 0.05346487135997383, -0.00022169172207983813, -0.0014012942173225059]], 0.02940540518556435,
        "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"),
    "reversed": ([[3285.55856699185, 1910.2168702755155, 1083.7960441994796, -0.01800595971881886, 0.05376035544928199, -0.00021261054102672663, -0.0020278527431480007]], -0.02940540518556435,
        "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"),
    "altitude": ([[3282.721115697278, 1923.7664110246067, 1075.2691419828334, -0.018609646253693046, 0.05416510148496582, -0.00011598787036728455, -0.000529253103003234], [3283.2153329585544, 1924.8524295050793, 1073.2238872051475, -0.018889890760735016, 0.05528803666395502, -0.00017475203092797773, -0.00036060047442538064], [3283.5086360524015, 1926.7697871342366, 1074.565146538837, -0.017437734661322802, 0.0526122911192913, -0.00014813168050043123, -0.00016358735415269456], [3289.8472992571365, 1927.6312782217183, 1076.405006016985, -0.01950841022563564, 0.054482569563637846, -0.0002145064065600346, -0.00011220400424257398], [3288.964928338418, 1929.6836622840367, 1073.7143004613197, -0.019313612622233335, 0.054433528110127416, -0.00039067904914037943, 0.00010225887580682135], [3290.4148577251094, 1930.070234781823, 1072.7895903871422, -0.017473983400300177, 0.050791515389967457, -0.0002836516252802161, 6.377379222115959e-05], [3291.0252095902893, 1925.170407967281, 1075.6619559127391, -0.015261939466719693, 0.04501061997431873, -0.00020821294027823623, -0.00047917773286419344]], 0.02768702466136223,
        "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"),
}[ARM]
NAMES_SHA = "2b60b8bef0f3a9e7a73c13f10186e9fc846da4e1a36755fbd4a17f42acfccd65"
if hashlib.sha256("\n".join(poses["image"]).encode()).hexdigest() != NAMES_SHA:
    raise RuntimeError("The order of the images does not match the calibration")
cal_pose = np.frombuffer(base64.b64decode(CALIB[2]), "<f4").reshape(-1, 7).astype(float)
cal_pose[:, :4] /= np.linalg.norm(cal_pose[:, :4], axis=1, keepdims=True)
def rotations(q):
    a, x, y, z = q.T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-a*z), 2*(x*z+a*y), 2*(x*y+a*z), 1-2*(x*x+z*z), 2*(y*z-a*x), 2*(x*z-a*y), 2*(y*z+a*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
ROT = rotations(cal_pose[:, :4]); CEN = -np.einsum("nji,nj->ni", ROT, cal_pose[:, 4:])
old = poses[["qw", "qx", "qy", "qz"]].to_numpy(float); old = rotations(old / np.linalg.norm(old, axis=1, keepdims=True))
change = np.linalg.norm(CEN + np.einsum("nji,nj->ni", old, poses[["tx", "ty", "tz"]].to_numpy(float)), axis=1)
say(f"camera positions moved by {np.median(change):.4f} (median), {change.max():.4f} (largest) scene units")
if change.max() > 0.5:
    raise RuntimeError("The refined poses do not match the scene")
poses[["qw", "qx", "qy", "qz", "tx", "ty", "tz"]] = cal_pose
poses.to_csv(TMP / f"poses_{ARM}.csv", index=False)
# velocity (camera frame, scene units per second) and turning rate (rad per second) from the neighbouring photos of the same video
at = {(g, f): i for i, (g, f) in enumerate(zip(poses["group"], poses["frame"]))}
MOTION = {}
for i, (g, f) in enumerate(zip(poses["group"], poses["frame"])):
    a, b = at.get((g, f - 1), i), at.get((g, f + 1), i); dt = int(poses["frame"].iloc[b] - poses["frame"].iloc[a])
    if not dt:
        raise RuntimeError(f"{poses['image'].iloc[i]} has no neighbour")
    D = ROT[b] @ ROT[a].T
    MOTION[Path(poses["image"].iloc[i]).stem] = [*(ROT[i] @ (CEN[b] - CEN[a]) / dt), *(np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / 2 / dt)]
if ARM == "learned":
    MOTION = {n: [0.0] * 6 for n in MOTION}
KEYS = ("f", "cx", "cy", "k1", "k2", "p1", "p2")
LENS = {g: {**dict(zip(KEYS, CALIB[0][i if len(CALIB[0]) > 1 else 0])), "readout_s": CALIB[1]} for i, g in enumerate(GROUPS)}
for a in LENS.values():
    a["f"] /= 3840; a["cx"] /= 3840; a["cy"] /= 2160                         # f and cx as fractions of the width, cy of the height
    if not (0.84 < a["f"] < 0.87 and abs(a["cx"] - 0.5) < 0.01 and abs(a["cy"] - 0.5) < 0.01):
        raise RuntimeError(f"Unexpected lens {a}")
(OUT / "distortion.json").write_text(json.dumps(LENS, indent=2)); (OUT / "motion.json").write_text(json.dumps(MOTION))
say(f"readout {CALIB[1] * 1000:.2f} ms; focal length at 4K by video: " + str({g: round(a["f"] * 3840, 1) for g, a in LENS.items()}))
und_file, und_done = DATA / "undistorted_uint8.npy", DATA / "undistorted.done"
if not und_done.is_file():                                     # undistorted once, at 4K, then reduced exactly like the original photos
    import cv2
    cv2.setNumThreads(1)
    ug = np.lib.format.open_memmap(und_file, mode="w+", dtype=np.uint8, shape=(len(poses), H, W, 3))
    def undistort(rows):
        size = mx = my = None
        with zipfile.ZipFile(data_zip) as z:
            for k in rows:
                a = np.asarray(Image.open(io.BytesIO(z.read("images/" + poses["image"].iloc[k]))).convert("RGB")); h, w = a.shape[:2]
                L = LENS[poses["group"].iloc[k]]
                if size != (w, h, L):
                    size = (w, h, L); f, cx, cy = L["f"] * w, L["cx"] * w, L["cy"] * h
                    x, y = np.meshgrid((np.arange(w) + 0.5 - cx) / f, (np.arange(h) + 0.5 - cy) / f); q = x * x + y * y; s = 1 + L["k1"] * q + L["k2"] * q * q
                    xd, yd = x * s + 2 * L["p1"] * x * y + L["p2"] * (q + 2 * x * x), y * s + L["p1"] * (q + 2 * y * y) + 2 * L["p2"] * x * y
                    mx, my = (xd * f + cx - 0.5).astype(np.float32), (yd * f + cy - 0.5).astype(np.float32)
                ug[k] = np.array(Image.fromarray(cv2.remap(a, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)).resize((W, H)))
    split_rows(range(len(poses)), undistort)
    ug.flush(); del ug
    und_done.write_text("ok")
say("photos undistorted")

# ---------------------------------------------------------------- 1c. starting points that fit the cameras of this arm
def rebuild(k, xy, j, X0):
    """Scene points from the training observations (view k, 4K pixel xy, point j) with the moving cameras: robust Gauss-Newton, 8 steps."""
    group = np.array([GROUPS.index(g) for g in poses["group"]]); L = np.array([[LENS[g][a] for a in KEYS] for g in GROUPS]) * [3840, 3840, 2160, 1, 1, 1, 1]
    names = [Path(n).stem for n in poses["image"]]; motion = np.array([MOTION[n] for n in names]); tau = CALIB[1] * (xy[:, 1] / 2160 - 0.5); L = L[group[k]].T
    def project(Y):
        x, y = Y[:, 0] / Y[:, 2], Y[:, 1] / Y[:, 2]; r = x * x + y * y; d = 1 + L[3] * r + L[4] * r * r
        return np.stack([L[0] * (x * d + 2 * L[5] * x * y + L[6] * (r + 2 * x * x)) + L[1], L[0] * (y * d + L[5] * (r + 2 * y * y) + 2 * L[6] * x * y) + L[2]], 1)
    def camera(X):
        Y = np.einsum("nij,nj->ni", ROT[k], X[j] - CEN[k]); return Y + (np.cross(motion[k, 3:], Y) - motion[k, :3]) * tau[:, None]
    n, X, count = len(X0), X0.copy(), np.bincount(j, minlength=len(X0))
    for _ in range(8):
        Y = camera(X); p = project(Y); e = xy - p; w = 1 / np.maximum(1, np.linalg.norm(e, axis=1) / 1.5); h = 1e-6 * Y[:, 2:]
        J = np.stack([(project(Y + h * np.eye(3)[a]) - p) / h for a in range(3)], 2) @ ROT[k]
        A, b = np.zeros((n, 3, 3)), np.zeros((n, 3))
        for a in range(3):
            b[:, a] = np.bincount(j, w * (J[:, :, a] * e).sum(1), n)
            for q in range(a, 3):
                A[:, a, q] = A[:, q, a] = np.bincount(j, w * (J[:, :, a] * J[:, :, q]).sum(1), n)
        A += (1e-5 * np.trace(A, axis1=1, axis2=2)[:, None, None] + 1e-9) * np.eye(3); X += np.linalg.solve(A, b[:, :, None])[:, :, 0]
    move = np.linalg.norm(X - X0, axis=1); bad = (count < 2) | ~np.isfinite(move) | (move > 1); from scipy.spatial import cKDTree
    near = cKDTree(X0[~bad]).query(X0[bad], k=8, workers=-1)[1]; X[bad] = X0[bad] + np.median((X - X0)[~bad][near], axis=1)      # too few views, or unstable: moves like its neighbours
    def size(Z, rows=slice(None)):
        return float(np.median(np.linalg.norm(xy - project(camera(Z)), axis=1)[rows]) * W / 3840)
    return X, {"points": n, "moved_with_neighbours": int(bad.sum()), "their_error_px": [size(X0, bad[j]), size(X, bad[j])] if bad[j].any() else None, "error_px_before": size(X0), "error_px_after": size(X)}

# ---------------------------------------------------------------- 2. COLMAP scenes: full (519 images)
# Images are lossless PNGs of the undistorted photos at 1600x900.
# Reason: both old loaders keep every decoded 4K image in RAM (about 13 GB per process).
train_rows = np.flatnonzero(poses["split"] == "train")
SCENES = {"full": train_rows}
if not (DATA / "scenes.done").is_file():
    (DATA / "images").mkdir(exist_ok=True)
    gt = np.load(und_file, mmap_mode="r")
    def write(rows):
        for k in rows:
            Image.fromarray(np.array(gt[k])).save(DATA / "images" / (Path(poses["image"].iloc[k]).stem + ".png"), compress_level=1)
    split_rows(train_rows, write)
    with zipfile.ZipFile(data_zip) as z:
        member = {m.lower().replace("\\", "/"): m for m in z.namelist()}
        pid, cams, pts, group_of = [], {}, [], dict(zip(poses["camera_id"], poses["group"]))
        if len(group_of) != len(poses):
            raise RuntimeError("Expected one camera entry per photo")
        for line in io.TextIOWrapper(z.open(member["sparse/cameras.txt"]), "utf-8-sig"):
            f = line.split()
            if not f or f[0].startswith("#"):
                continue
            p = f[4:] if f[1] == "PINHOLE" else [f[4], *f[4:]]        # SIMPLE_PINHOLE: fx = fy = f
            if f[1] not in ("PINHOLE", "SIMPLE_PINHOLE") or len(p) != 4:
                raise RuntimeError(f"Unexpected camera line: {line[:80]}")
            if int(f[0]) not in group_of:
                continue
            wide, high = int(f[2]), int(f[3]); L = LENS[group_of[int(f[0])]]
            cams[int(f[0])] = " ".join(map(str, [f[0], "PINHOLE", wide, high, L["f"] * wide, L["f"] * wide, L["cx"] * wide, L["cy"] * high]))
        for line in io.TextIOWrapper(z.open(member["sparse/points3d.txt"]), "utf-8-sig"):
            f = line.split(None, 7)
            if f and not f[0].startswith("#"):
                pts.append(f[1:7]); pid.append(int(f[0]))
    if len(pts) != N_POINTS:
        raise RuntimeError(f"Expected {N_POINTS:,} initial points, found {len(pts):,}")
    a = np.array(pts, dtype=np.float64); del pts
    v = np.zeros(len(a), dtype=[(n, "f4") for n in ("x", "y", "z", "nx", "ny", "nz")] + [(n, "u1") for n in ("red", "green", "blue")])
    for i, n in enumerate(("x", "y", "z", "red", "green", "blue")):
        v[n] = a[:, i]
    with zipfile.ZipFile(data_zip) as z:
        ids, obs = dict(zip(poses["image_id"][train_rows], train_rows)), []
        with z.open(member["sparse/images.txt"]) as g:
            lines = (l for l in g if not l.lstrip(b"\xef\xbb\xbf").startswith(b"#"))
            for line in lines:
                body = next(lines, b""); i = ids.get(int(line.split(None, 1)[0]))
                if i is not None:                              # validation, test, buffer and excluded images are skipped
                    q = np.array(body.split(), dtype=np.float64).reshape(-1, 3); q = q[q[:, 2] >= 0]; obs.append(np.c_[np.full(len(q), i), q])
    if len(obs) != len(train_rows):
        raise RuntimeError(f"Observations of {len(obs)} training images, expected {len(train_rows)}")
    obs, pid = np.concatenate(obs), np.array(pid); o = np.argsort(pid); i = np.clip(np.searchsorted(pid[o], obs[:, 3].astype(np.int64)), 0, len(pid) - 1); ok = pid[o][i] == obs[:, 3]
    xyz, START = rebuild(obs[ok, 0].astype(int), obs[ok, 1:3] * 3840 / wide, o[i][ok], a[:, :3])
    for i, n in enumerate("xyz"):
        v[n] = xyz[:, i]
    (OUT / "start_points.json").write_text(json.dumps(START)); say(f"starting points: {START}"); del obs, xyz
    if START["error_px_after"] > 0.5:
        raise RuntimeError("The starting points do not fit the cameras. Send this output.")
    for s, rows in SCENES.items():
        sparse = DATA / s / "sparse/0"; sparse.mkdir(parents=True, exist_ok=True)
        link = DATA / s / "images"
        if not link.exists():
            link.symlink_to(DATA / "images")
        t = poses.iloc[rows]
        with open(sparse / "images.txt", "w") as g:
            for r in t[["image_id", "qw", "qx", "qy", "qz", "tx", "ty", "tz", "camera_id", "image"]].itertuples(index=False):
                g.write(" ".join(str(c) for c in r[:-1]) + f" {Path(r[-1]).stem}.png\n\n")     # empty observation line: not used
        (sparse / "cameras.txt").write_text("\n".join(cams[int(c)] for c in sorted(set(t["camera_id"]))) + "\n")
        PlyData([PlyElement.describe(v, "vertex")]).write(str(sparse / "points3D.ply"))
    (DATA / "scenes.done").write_text("ok")
say(f"scene ready: {len(train_rows)} training images, {N_POINTS:,} initial points")

# ---------------------------------------------------------------- 3. official code, one private rasterizer per method
def prepare():
    """Clone the pinned commit and build its extensions into their own folder; the installed Kerbl ones are not touched."""
    title, url, commit, _, packages, module = SOURCE
    root = DATA / "code"
    if not (DATA / "built").is_file():
        shutil.rmtree(root, ignore_errors=True); shutil.rmtree(LIB, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", url, str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "-q", commit], check=True)
        if METHOD == "mcmc":                                          # its rasterizer is a git submodule
            subprocess.run(["git", "-C", str(root), "submodule", "update", "-q", "--init", "--recursive", "submodules/diff-gaussian-rasterization"], check=True)
        from torch.utils.cpp_extension import CUDA_HOME
        gpu = torch.cuda.get_device_properties(0)
        env = dict(os.environ, CUDA_HOME=str(CUDA_HOME), MAX_JOBS="4", TORCH_CUDA_ARCH_LIST=f"{gpu.major}.{gpu.minor}")
        for package in packages:
            src = CODE / "submodules" / package
            header = src / "cuda_rasterizer/rasterizer_impl.h"
            if header.is_file() and "<cstdint>" not in header.read_text():             # same compiler fix as R0.03b
                header.write_text(header.read_text().replace("#include <vector>", "#include <vector>\n#include <cstdint>", 1))
            forward = src / "cuda_rasterizer/forward.cu"
            if forward.is_file() and "cub::Max()" in forward.read_text():              # FastGS: cub::Max is gone from the newer CUDA headers; same operation
                forward.write_text(forward.read_text().replace("cub::Max()", "MaxU32()").replace("#include <cub/cub.cuh>",
                    "#include <cub/cub.cuh>\n#include <cstdint>\nstruct MaxU32 { __host__ __device__ uint32_t operator()(uint32_t a, uint32_t b) const { return a > b ? a : b; } };", 1))
            build_log = OUT / f"build_{package}.log"
            with open(build_log, "w") as log:
                code_ = subprocess.run([sys.executable, "-m", "pip", "install", "-v", "--no-build-isolation", "--no-deps", "--no-cache-dir",
                                        "--target", str(LIB), str(src)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if code_:
                lines = build_log.read_text(errors="replace").splitlines()
                raise RuntimeError(f"{title}: {package} failed to build\n" + "\n".join([l for l in lines if "error" in l.lower()][:12] or lines[-30:]))
    names = [module] + (["fused_ssim"] if "fused-ssim" in packages else [])
    probe = f"import sys, importlib; sys.path.insert(0, {str(LIB)!r}); import torch\nfor n in {names!r}:\n    f = importlib.import_module(n).__file__; assert f.startswith({str(LIB)!r}), f"
    subprocess.run([sys.executable, "-c", probe], check=True)
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise RuntimeError(f"{title}: unexpected commit {head}")
    (DATA / "built").write_text("ok")
    say(f"{title}: commit {commit[:7]}, extensions built")
if METHOD != "kerbl":                                                    # Kerbl: repository and extensions of R0.01-R0.03
    prepare()

TRAINER = r'''
# Runs the official train.py. Changes to the cameras: the principal point, and Gaussian centres shifted by the motion during the readout. Training images are kept as uint8 (same values: uint8 / 255) to save RAM.
import json, math, os, random, runpy, sys, types
code, lib, report, seed = sys.argv[1:5]
seed = int(seed)
sys.path[:0] = [lib, code]
import numpy as np
import torch
try:
    import websockets                              # FastGS imports it for its viewer, which is off
except ImportError:
    sys.modules["websockets"] = types.ModuleType("websockets")
import scene
import utils.camera_utils as cu
GPU = "cuda" if torch.cuda.is_available() else "cpu"

ARM, LEVEL = os.environ["ARM"], json.loads(os.environ["LEVELS"])
class LeanCamera(cu.Camera):
    ready, count = False, 0
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if getattr(self, "alpha_mask", None) is not None:              # all ones here; one value is enough
            if not bool((self.alpha_mask == 1).all()):
                raise RuntimeError("Unexpected alpha channel")
            self.alpha_mask = torch.ones(1, 1, 1)
        P = self.projection_matrix.clone()                             # stored transposed
        L = CAM[self.image_name.split("_")[0]]; P[2, 0] += 2 * L["cx"] - 1; P[2, 1] += 2 * L["cy"] - 1
        self.projection_matrix, self.full_proj_transform = P, self.world_view_transform @ P
        LeanCamera.count += 1
        self.ready = True
    @property
    def original_image(self):
        x = self._bytes.to(GPU if self.ready else "cpu").float() / 255.0
        return x * math.exp(-LEVEL[self.image_name]) if ARM == "meter" and self.ready else x
    @original_image.setter
    def original_image(self, x):
        self._bytes = (x * 255).round().byte().cpu()

cu.Camera = LeanCamera
if seed:                           # the official scripts always seed with 0
    import utils.general_utils as gu
    official = gu.safe_state
    def safe_state(silent):
        official(silent)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    gu.safe_state = safe_state

MOTION, CAM = json.load(open(os.environ["MOTION_FILE"])), json.loads(os.environ["CAM"])
class Moved:
    """The Gaussians as camera `name` meets them: each centre is shifted by the drone motion at the moment its image row is read.
    m: velocity, turning rate and, when learned, a small pose correction (translation, rotation), all in the camera frame."""
    def __init__(self, pc, view, name, W, H, m=None):
        self._pc, L = pc, CAM[name.split("_")[0]]
        m = torch.tensor(MOTION[name], dtype=torch.float32, device=view.device) if m is None else m
        R, x = view[:3, :3], pc.get_xyz.detach(); X = x @ R + view[3, :3]
        D = torch.cross(m[None, 3:6].expand_as(X), X, dim=1) - m[:3]
        with torch.no_grad():
            t = torch.zeros_like(X[:, :1])
            for _ in range(3):
                Y = X + D * t; row = L["f"] * W * Y[:, 1:2] / Y[:, 2:].clamp_min(0.01) / H + L["cy"] - 0.5
                t = L["readout_s"] * row.clamp(-0.6, 0.6)
        move = D * t
        if len(m) == 12:
            move = move + m[6:9] + torch.cross(m[None, 9:].expand_as(X), X, dim=1)
        self._shift = move @ R.T
    @property
    def get_xyz(self):
        return self._pc.get_xyz + self._shift
    def __getattr__(self, n):
        return getattr(self._pc, n)
EXPO, last = {}, {"n": 0, "opt": None}
LEARN, MOVE, move = os.environ["LEARN"] == "1", {}, {"opt": None, "n": 0}
def motion_of(cam, pc):
    """Velocity / depth, turning rate | translation / depth, rotation of one photo: start at zero, Adam, step 0.01 (motion) and 0.0002 (pose), falling tenfold."""
    if cam.image_name not in MOVE:
        with torch.no_grad():
            z = (pc.get_xyz @ cam.world_view_transform[:3, 2:3] + cam.world_view_transform[3, 2]).flatten(); z = float(z[z > 0].median())
        p = [torch.nn.Parameter(torch.zeros(6, device=GPU)), torch.nn.Parameter(torch.zeros(6, device=GPU))]
        MOVE[cam.image_name] = (p, torch.tensor([z, z, z, 1, 1, 1], device=GPU))
        groups = [{"params": [p[0]], "lr": 0.01, "first": 0.01}, {"params": [p[1]], "lr": 0.0002, "first": 0.0002}]
        if move["opt"] is None:
            move["opt"] = torch.optim.Adam(groups, eps=1e-15)
        else:
            for g in groups:
                move["opt"].add_param_group(g)
    if torch.is_grad_enabled():
        move["n"] += 1
        for g in move["opt"].param_groups:
            g["lr"] = g["first"] * 0.1 ** min(1.0, move["n"] / total)
    p, unit = MOVE[cam.image_name]
    return torch.cat([p[0] * unit, p[1] * unit])
if ARM != "meter":                   # learned brightness: applied to the training render, stepped with its own Adam after every backward pass
    import gaussian_renderer
    official_render, total = gaussian_renderer.render, int(sys.argv[sys.argv.index("--iterations") + 1])
    def render(cam, *a, **k):
        learn = LEARN and torch.is_grad_enabled()
        if learn and move["opt"] is not None:                          # gradient of the previous iteration
            move["opt"].step(); move["opt"].zero_grad(set_to_none=True)
        m = motion_of(cam, a[0]) if LEARN else None
        out = official_render(cam, Moved(a[0], cam.world_view_transform, cam.image_name, cam.image_width, cam.image_height, m), *a[1:], **k)
        if not torch.is_grad_enabled():
            return out
        if last["opt"] is not None:                                    # gradient of the previous iteration
            last["opt"].step(); last["opt"].zero_grad(set_to_none=True)
        last["n"] += 1
        key = cam.image_name if ARM == "affine" else cam.image_name.split("_")[0]
        if key not in EXPO:
            EXPO[key] = torch.nn.Parameter(torch.eye(3, 4, device=GPU) if ARM == "affine" else torch.zeros(3, device=GPU))
            if last["opt"] is None:
                last["opt"] = torch.optim.Adam([EXPO[key]], lr=0.01)
            else:
                last["opt"].add_param_group({"params": [EXPO[key]]})
        for g in last["opt"].param_groups:
            g["lr"] = 0.01 * 0.1 ** min(1.0, last["n"] / total)
        img, e = out["render"], EXPO[key]
        img = torch.einsum("ij,jhw->ihw", e[:, :3], img) + e[:, 3, None, None] if ARM == "affine" else img * e.exp()[:, None, None]
        return {**out, "render": img}
    gaussian_renderer.render = render
sys.argv = [code + "/train.py"] + sys.argv[5:]
runpy.run_path(sys.argv[0], run_name="__main__")
if not LeanCamera.count:
    raise RuntimeError("The corrected cameras were not used")
if LEARN and not MOVE:
    raise RuntimeError("The learned motion was not used")
if ARM != "meter" and not EXPO:
    raise RuntimeError("The learned brightness was not used")
open(report, "w").write(json.dumps({"peak_GB": torch.cuda.max_memory_allocated() / 2**30 if GPU == "cuda" else 0,
                                     "corrected_cameras": LeanCamera.count, "motion": {k: torch.cat([p[0] * u, p[1] * u]).tolist() for k, (p, u) in MOVE.items()}, "expo": {k: v.detach().cpu().tolist() for k, v in EXPO.items()}}))
'''
RENDERER = r'''
# Renders validation views (and 1/9 of the training views) with the official renderer of the method; float32, not clamped.
import json, os, sys
from types import SimpleNamespace
code, lib, method, ply, poses_csv, out, n_max, W, H = sys.argv[1:]
sys.path[:0] = [lib, code]
import numpy as np
import pandas as pd
import torch
import scene
from scene.gaussian_model import GaussianModel
import gaussian_renderer
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2
W, H = int(W), int(H)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
poses = pd.read_csv(poses_csv)
rows = np.concatenate([np.flatnonzero(poses["split"] == "val"), np.flatnonzero(poses["split"] == "train")[::9]])[:int(n_max)]
model = GaussianModel(3)
model.load_ply(ply)
model.active_sh_degree = 3
def camera_of(g):
    """Field of view and projection matrix of the lens of video g."""
    L = json.loads(os.environ["CAM"])[g]; FX, PP = L["f"] * W, (2 * L["cx"] - 1, 2 * L["cy"] - 1)
    fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
    proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
    proj[2, 0] += PP[0]; proj[2, 1] += PP[1]
    p = torch.tensor([1.5, -0.7, 4.0, 1.0], device=DEV) @ proj       # check: a point lands at f * X / Z + principal point
    want = (FX * 1.5 / 4 + W / 2 * (1 + PP[0]), FX * -0.7 / 4 + H / 2 * (1 + PP[1]))
    got = ((p[0] / p[3] + 1) * W / 2, (p[1] / p[3] + 1) * H / 2)
    if max(abs(float(g_) - w) for g_, w in zip(got, want)) > 0.01:
        raise RuntimeError(f"Projection check failed: {got} instead of {want}")
    return fovx, fovy, proj
render = gaussian_renderer.render_fastgs if method == "fast" else gaussian_renderer.render
pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
extra = {"mult": 0.5} if method == "fast" else {}         # official rendering default
bg = torch.zeros(3, device=DEV)
ARM, LEVEL, expo = os.environ["ARM"], json.loads(os.environ["LEVELS"]), json.load(open(out + "_report.json"))["expo"]
learned = json.load(open(out + "_report.json"))["motion"]
stem = [n.rsplit(".", 1)[0] for n in poses["image"]]
def brightness(k):
    """3x4 colour matrix of view k. A validation view uses its video or its neighbours in flight time, never its own photo."""
    g, M = poses["group"].iloc[k], np.eye(3, 4)
    if ARM == "meter":
        return M * np.exp(LEVEL[stem[k]])
    if ARM == "video":
        M[:, :3] = np.diag(np.exp(expo[g])) if g in expo else M[:, :3]
        return M
    if stem[k] in expo:
        return np.array(expo[stem[k]])
    f, t = poses["frame"].iloc[k], poses[(poses["split"] == "train") & (poses["group"] == g)].sort_values("frame")
    t = [(q, np.array(expo[n.rsplit(".", 1)[0]])) for q, n in zip(t["frame"], t["image"]) if n.rsplit(".", 1)[0] in expo]
    lo, hi = [q for q in t if q[0] < f][-1:], [q for q in t if q[0] > f][:1]
    if lo and hi:
        s = (f - lo[0][0]) / (hi[0][0] - lo[0][0]); return (1 - s) * lo[0][1] + s * hi[0][1]
    return (lo or hi or [(0, M)])[0][1]
MOTION, CAM = json.load(open(os.environ["MOTION_FILE"])), json.loads(os.environ["CAM"])
class Moved:
    """The Gaussians as camera `name` meets them: each centre is shifted by the drone motion at the moment its image row is read.
    m: velocity, turning rate and, when learned, a small pose correction (translation, rotation), all in the camera frame."""
    def __init__(self, pc, view, name, W, H, m=None):
        self._pc, L = pc, CAM[name.split("_")[0]]
        m = torch.tensor(MOTION[name], dtype=torch.float32, device=view.device) if m is None else m
        R, x = view[:3, :3], pc.get_xyz.detach(); X = x @ R + view[3, :3]
        D = torch.cross(m[None, 3:6].expand_as(X), X, dim=1) - m[:3]
        with torch.no_grad():
            t = torch.zeros_like(X[:, :1])
            for _ in range(3):
                Y = X + D * t; row = L["f"] * W * Y[:, 1:2] / Y[:, 2:].clamp_min(0.01) / H + L["cy"] - 0.5
                t = L["readout_s"] * row.clamp(-0.6, 0.6)
        move = D * t
        if len(m) == 12:
            move = move + m[6:9] + torch.cross(m[None, 9:].expand_as(X), X, dim=1)
        self._shift = move @ R.T
    @property
    def get_xyz(self):
        return self._pc.get_xyz + self._shift
    def __getattr__(self, n):
        return getattr(self._pc, n)
def motion_at(k):
    """Learned motion: of the photo itself for a training view, of its neighbours in flight time for a validation view. None: use the calibrated one."""
    if os.environ["LEARN"] != "1":
        return None
    def value():
        if stem[k] in learned:
            return learned[stem[k]]
        f, t = poses["frame"].iloc[k], poses[(poses["split"] == "train") & (poses["group"] == poses["group"].iloc[k])].sort_values("frame")
        t = [(q, np.array(learned[n.rsplit(".", 1)[0]])) for q, n in zip(t["frame"], t["image"]) if n.rsplit(".", 1)[0] in learned]
        lo, hi = [q for q in t if q[0] < f][-1:], [q for q in t if q[0] > f][:1]
        if lo and hi:
            s = (f - lo[0][0]) / (hi[0][0] - lo[0][0]); return (1 - s) * lo[0][1] + s * hi[0][1]
        return (lo or hi or [(0, np.zeros(12))])[0][1]
    return torch.tensor(np.asarray(value()), dtype=torch.float32, device=DEV)
images = np.lib.format.open_memmap(out + ".npy", mode="w+", dtype=np.float32, shape=(len(rows), 3, H, W))
with torch.no_grad():
    for i, k in enumerate(rows):
        r = poses.iloc[k]; fovx, fovy, proj = camera_of(r.group)
        q = np.array([r.qw, r.qx, r.qy, r.qz], float); w, x, y, z = q / np.linalg.norm(q)
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        view = torch.tensor(getWorld2View2(R.T, np.array([r.tx, r.ty, r.tz], float))).transpose(0, 1).to(DEV)
        cam = SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view,
                              full_proj_transform=view @ proj, camera_center=view.inverse()[3, :3])
        img, M = render(cam, Moved(model, view, stem[k], W, H, motion_at(k)), pipe, bg, **extra)["render"], torch.tensor(brightness(k), dtype=torch.float32, device=DEV)
        images[i] = (torch.einsum("ij,jhw->ihw", M[:, :3], img) + M[:, 3, None, None]).cpu().numpy()
images.flush()
alpha = model.get_opacity[:, 0]
open(out + ".json", "w").write(json.dumps({"rows": rows.tolist(), "gaussians": len(alpha), "alpha_below_0.005": int((alpha < 0.005).sum())}))
'''
SCORER = r'''
# Same metric code as the other experiments (Kerbl SSIM and LPIPS-VGG). The render is clamped to [0, 1] for every method,
# as the Kerbl renderer does by itself; PSNR_raw is the value without clamping.
import json, sys
repo, method, renders, poses_csv, gt_file, und_file, lens_file, out, dev = sys.argv[1:]
sys.path.insert(0, repo)
import numpy as np
import pandas as pd
import torch
from PIL import Image
from utils.loss_utils import ssim
from lpipsPyTorch.modules.lpips import LPIPS
poses, info = pd.read_csv(poses_csv), json.load(open(renders + ".json"))
imgs, GT = np.load(renders + ".npy", mmap_mode="r"), np.load(gt_file, mmap_mode="r")
UND, L = np.load(und_file, mmap_mode="r"), json.load(open(lens_file))
import cv2
H, W = GT.shape[1:3]
def maps(L):
    f, cx, cy = L["f"] * W, L["cx"] * W, L["cy"] * H
    xd, yd = np.meshgrid((np.arange(W) + 0.5 - cx) / f, (np.arange(H) + 0.5 - cy) / f); x, y = xd, yd
    for _ in range(20):                                            # pinhole position seen by each pixel of the original photo
        q = x * x + y * y; s = 1 + L["k1"] * q + L["k2"] * q * q
        x, y = (xd - 2 * L["p1"] * x * y - L["p2"] * (q + 2 * x * x)) / s, (yd - L["p1"] * (q + 2 * y * y) - 2 * L["p2"] * x * y) / s
    mx, my = (x * f + cx - 0.5).astype(np.float32), (y * f + cy - 0.5).astype(np.float32)
    return mx, my
MAPS = {g: maps(L[g]) for g in L}
lpips, rows, shown = LPIPS("vgg", "0.1").to(dev).eval(), [], set()
with torch.no_grad():
    for i, k in enumerate(info["rows"]):
        p = poses.iloc[k]
        mx, my = MAPS[p["group"]]
        plain = np.array(imgs[i]).transpose(1, 2, 0)
        raw = torch.from_numpy(cv2.remap(plain, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).transpose(2, 0, 1).copy()).to(dev)
        img = raw.clamp(0, 1)
        ref = torch.from_numpy(np.array(GT[k])).to(dev).permute(2, 0, 1).float() / 255
        r = {"arm": method, "image": p["image"], "group": p["group"], "frame": p["frame"], "split": p["split"],
             "PSNR": (-10 * torch.log10(torch.mean((img - ref) ** 2))).item(),
             "PSNR_pinhole": float(-10 * np.log10(np.mean((np.clip(plain, 0, 1) - np.asarray(UND[k], np.float32) / 255) ** 2))),
             "PSNR_raw": (-10 * torch.log10(torch.mean((raw - ref) ** 2))).item()}
        if p["split"] == "val":
            r["SSIM"], r["LPIPS"] = ssim(img, ref).item(), lpips(img[None], ref[None]).item()
            if p["group"] not in shown:
                shown.add(p["group"])
                jpg = (img * 255).byte().permute(1, 2, 0).cpu().numpy()
                Image.fromarray(jpg).save(f"{out}_{p['group']}.jpg", quality=92)
        rows.append(r)
d = pd.DataFrame(rows)
if not np.isfinite(d["PSNR"]).all():
    raise RuntimeError("Non-finite PSNR")
d.to_csv(out + "_per_view.csv", index=False)
'''
script = {}
for n, text in (("trainer", TRAINER), ("renderer", RENDERER), ("scorer", SCORER)):
    script[n] = DATA / f"e16_03_{n}.py"
    script[n].write_text(text, encoding="utf-8"); shutil.copy(script[n], OUT)

# ---------------------------------------------------------------- 4. run: smoke test, then 30,000 iterations; one method per GPU
RUNNING, STOP = set(), threading.Event()
def ply_of(m):
    return MODELS / m / f"point_cloud/iteration_{ITERS}/point_cloud.ply"

def run(tag, cmd, gpu, cwd, total=None):
    """Run one process with a log file; print progress when total is given."""
    if STOP.is_set():
        raise RuntimeError("stopped")
    log = OUT / f"{tag}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", LEARN=str(int(ARM == "learned")), ARM="affine", LEVELS="{}", CAM=json.dumps(LENS), MOTION_FILE=str(OUT / "motion.json"),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    start, shown = time.time(), 0
    with open(log, "w") as f:
        proc = subprocess.Popen([sys.executable, *map(str, cmd)], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
    RUNNING.add(proc)
    while proc.poll() is None:
        time.sleep(5)
        if total:
            text = log.read_text(errors="replace")[-4000:]
            steps = re.findall(rf"(\d+)/{total} \[", text)
            if steps and int(steps[-1]) // 2500 > shown:
                it = int(steps[-1]); shown = it // 2500
                loss = re.findall(r"(?<!Depth )Loss=([\d.]+)", text)
                say(f"gpu{gpu} {tag}: iter {it}/{total}, loss {loss[-1] if loss else '?'}, "
                    f"about {(time.time() - start) / it * (total - it) / 60:.0f} min left")
    RUNNING.discard(proc)
    if proc.returncode:
        tail = "\n".join(log.read_text(errors="replace").replace("\r", "\n").splitlines()[-25:])
        raise RuntimeError(f"{tag} failed (exit {proc.returncode}). Last log lines:\n{tail}")
    return (time.time() - start) / 60

def pipeline(m, gpu):
    variant, seed = m.rsplit("_s", 1)
    def train(tag, scene, model_dir, iters, *more):
        shutil.rmtree(model_dir, ignore_errors=True)                   # leftovers of an interrupted run
        return run(tag, [script["trainer"], CODE, LIB, DATA / f"{tag}_report.json", seed, "-s", DATA / scene, "-m", model_dir,
                         "--iterations", iters, "--resolution", W, "--data_device", "cpu", "--sh_degree", 3, "--lambda_dssim", 0.2,
                         "--save_iterations", iters, "--test_iterations", -1, *VARIANTS[variant], *more], gpu, CODE, iters)
    def score(tag, ply, n_max, folder=OUT):
        run(f"{tag}_render", [script["renderer"], CODE, LIB, METHOD, ply, TMP / f"poses_{ARM}.csv", DATA / tag, n_max, W, H], gpu, CODE)
        run(f"{tag}_score", [script["scorer"], REPO, tag, DATA / tag, TMP / f"poses_{ARM}.csv", gt_file, und_file, OUT / "distortion.json", folder / tag, DEV], gpu, REPO)
        (DATA / f"{tag}.npy").unlink()
        info = json.loads((DATA / f"{tag}.json").read_text()); info.pop("rows")
        return info
    if (OUT / f"{m}_done.json").is_file() and ply_of(m).is_file():
        say(f"{m}: already finished"); return
    if not (OUT / f"{m}_trained.json").is_file() or not ply_of(m).is_file():
        n, folder = SMOKE["iterations"], DATA / f"{m}_smoke_model"
        t = train(f"{m}_smoke", "full", folder, n, "--densify_until_iter", SMOKE["densify_until_iter"])
        score(f"{m}_smoke", folder / f"point_cloud/iteration_{n}/point_cloud.ply", 3, DATA)
        shutil.rmtree(folder)
        say(f"gpu{gpu} {m}: smoke test passed ({t:.1f} min); training on {len(train_rows)} images starts")
        minutes = train(m, "full", MODELS / m, ITERS)
        report = json.loads((DATA / f"{m}_report.json").read_text()); (OUT / f"{m}_brightness.json").write_text(json.dumps(report.pop("expo"))); (OUT / f"{m}_motion.json").write_text(json.dumps(report.pop("motion")))
        (OUT / f"{m}_trained.json").write_text(json.dumps({"train_minutes": minutes, **report, "sha256": sha(ply_of(m)),
                                                           "ply_MB": ply_of(m).stat().st_size / 2**20}))
    say(f"gpu{gpu} {m}: training done, scoring")
    info = {"method": SOURCE[0], "variant": variant, "seed": int(seed), "commit": SOURCE[2], "options": [str(o) for o in VARIANTS[variant]],
            **score(m, ply_of(m), 9999), **json.loads((OUT / f"{m}_trained.json").read_text())}
    for p in (MODELS / m).rglob("*.ply"):                              # keep only the trained model
        if p != ply_of(m):
            p.unlink()
    (OUT / f"{m}_done.json").write_text(json.dumps(info, indent=2))
    say(f"gpu{gpu} {m}: DONE")

# Download the LPIPS weights once, before the trainings need them.
subprocess.run([sys.executable, "-c", "from lpipsPyTorch.modules.lpips import LPIPS; LPIPS('vgg', '0.1')"], cwd=REPO, check=True)
gpus = Queue()
n_gpu = max(1, torch.cuda.device_count())
for g in range(n_gpu):
    gpus.put(g)
if n_gpu < 2:
    print("WARNING: one GPU only; expect about twice the time. If it does not fit in the session, set SEEDS to a single seed.")
failed = {}
def worker(m):
    g = gpus.get()
    try:
        pipeline(m, g)
    except Exception as e:
        failed[m] = str(e)
        print(f"\n{m} FAILED: {e}\n", flush=True)
    finally:
        gpus.put(g)
threads = [threading.Thread(target=worker, args=(m,), daemon=True) for m in METHODS]
try:
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(1)
except BaseException:                                                   # Stop button: do not leave trainings behind
    STOP.set()
    for proc in list(RUNNING):
        proc.kill()
    raise

# ---------------------------------------------------------------- 5. table
done = [m for m in METHODS if (OUT / f"{m}_done.json").is_file()]
infos = {m: json.loads((OUT / f"{m}_done.json").read_text()) for m in done}
# Reference: "readout" of E16.02, mean of seeds 0 and 1 per validation photo
BEST = {"110m_0041": (32.4641, 0.93366, 0.11534), "110m_0042": (32.3345, 0.93325, 0.11589), "110m_0043": (32.2844, 0.93261, 0.11472), "110m_0044": (32.1103, 0.93165, 0.11463),
        "110m_0045": (32.0149, 0.93180, 0.11507), "110m_0046": (31.8416, 0.93027, 0.11952), "110m_0047": (31.7959, 0.92943, 0.11839), "110m_0048": (31.6625, 0.93048, 0.11780),
        "110m_0049": (31.5250, 0.92923, 0.11826), "110m_0050": (31.2236, 0.92847, 0.11865), "110m_0051": (31.2818, 0.92914, 0.11907), "110m_0052": (31.1904, 0.92871, 0.11944),
        "110m_0053": (31.1869, 0.92596, 0.12007), "110m_0054": (31.5239, 0.92822, 0.11910), "160m_0035": (29.1897, 0.87424, 0.14957), "160m_0036": (28.9505, 0.87314, 0.15092),
        "160m_0037": (28.6357, 0.86874, 0.15295), "160m_0038": (28.4943, 0.86685, 0.15575), "160m_0039": (28.2035, 0.86125, 0.16055), "160m_0040": (27.7259, 0.85631, 0.16386),
        "160m_0041": (27.3171, 0.85085, 0.16811), "160m_0042": (26.9224, 0.84739, 0.16789), "160m_0043": (26.5916, 0.84516, 0.16850), "160m_0044": (26.3510, 0.84342, 0.17122),
        "160m_0045": (26.6631, 0.84619, 0.16935), "160m_0046": (26.9874, 0.85165, 0.16933), "160m_0047": (27.2849, 0.85641, 0.16811), "200m_0029": (28.0944, 0.87895, 0.14177),
        "200m_0030": (27.9366, 0.87676, 0.14516), "200m_0031": (27.9176, 0.87544, 0.14271), "200m_0032": (27.8950, 0.87664, 0.14311), "200m_0033": (28.1137, 0.87782, 0.14096),
        "200m_0034": (28.3897, 0.88075, 0.13922), "200m_0035": (28.7206, 0.88555, 0.13558), "200m_0036": (29.0167, 0.88852, 0.13411), "200m_0037": (29.1903, 0.88975, 0.13214),
        "200m_0038": (29.3908, 0.89309, 0.13064), "257m_0039": (30.5436, 0.91251, 0.10543), "257m_0040": (30.4990, 0.91036, 0.10764), "257m_0041": (30.6645, 0.91044, 0.10961),
        "257m_0042": (30.8331, 0.91168, 0.10921), "257m_0043": (30.8545, 0.91237, 0.10737), "257m_0044": (30.8113, 0.91317, 0.10932), "257m_0045": (30.9460, 0.91410, 0.10961),
        "257m_0046": (31.0948, 0.91725, 0.10824), "257m_0047": (31.4699, 0.92019, 0.10453), "257m_0048": (31.5323, 0.92156, 0.10162), "350m_0039": (31.4229, 0.92026, 0.09623),
        "350m_0040": (31.3106, 0.91844, 0.09804), "350m_0041": (31.0898, 0.91692, 0.10014), "350m_0042": (30.8873, 0.91466, 0.10213), "350m_0043": (30.9904, 0.91467, 0.10424),
        "350m_0044": (31.2007, 0.91597, 0.10431), "350m_0045": (31.2831, 0.91569, 0.10435), "350m_0046": (31.4302, 0.91734, 0.10551), "350m_0047": (31.5837, 0.91782, 0.10605),
        "350m_0048": (31.7394, 0.91971, 0.10451), "450m_0016": (32.0533, 0.92125, 0.10179), "450m_0017": (31.7683, 0.91927, 0.10113), "450m_0018": (31.6180, 0.92163, 0.09963),
        "450m_0019": (31.4067, 0.92398, 0.09870), "55m_0075": (29.6066, 0.89190, 0.16303), "55m_0076": (29.2797, 0.88703, 0.16784), "55m_0077": (28.8307, 0.88740, 0.17038),
        "55m_0078": (28.4012, 0.88707, 0.17099), "55m_0079": (27.9541, 0.88581, 0.16933), "55m_0080": (27.7288, 0.88506, 0.16796), "55m_0081": (27.6234, 0.88597, 0.16937),
        "55m_0082": (27.4490, 0.88636, 0.16864), "55m_0083": (27.4666, 0.89171, 0.16690), "55m_0084": (27.6813, 0.89347, 0.16360), "55m_0085": (28.0897, 0.89671, 0.16284),
        "55m_0086": (28.4542, 0.89991, 0.16039), "55m_0087": (28.8245, 0.90297, 0.15816), "55m_0088": (29.1093, 0.90514, 0.15531)}
BEST = pd.DataFrame(BEST, index=["PSNR", "SSIM", "LPIPS"]).T
rows = [{"model": "readout E16.02 (2 seeds)", "train_PSNR": 33.156, "val_PSNR": BEST["PSNR"].mean(), "SSIM": BEST["SSIM"].mean(), "LPIPS": BEST["LPIPS"].mean(),
         **BEST.groupby(BEST.index.str.split("_").str[0])["PSNR"].mean().reindex(GROUPS).to_dict()}]
for m in done:
    for tag in [m]:
        d, i = pd.read_csv(OUT / f"{tag}_per_view.csv"), infos[m]
        v = d[d["split"] == "val"]
        if len(v) != 75:
            raise RuntimeError(f"{tag}: expected 75 validation views, found {len(v)}")
        rows.append({"model": tag, "val_PSNR": v["PSNR"].mean(), "SSIM": v["SSIM"].mean(), "LPIPS": v["LPIPS"].mean(), "PSNR_pinhole": v["PSNR_pinhole"].mean(), "PSNR_raw": v["PSNR_raw"].mean(),
                     "train_PSNR": d.loc[d["split"] == "train", "PSNR"].mean(), "gaussians": i["gaussians"],
                     "below_18dB": int((v["PSNR"] < 18).sum()), "train_min": i["train_minutes"], "peak_GB": i["peak_GB"],
                     **v.groupby("group")["PSNR"].mean().reindex(GROUPS).to_dict()})
table = pd.DataFrame(rows)
table.to_csv(OUT / "E16_03_table.csv", index=False)
(OUT / "E16_03_summary.json").write_text(json.dumps({"experiment": f"E16.03 rolling shutter, {ARM}", "runs": infos, "failed": failed,
    "rule": "1: learned - readout below 0; 2: reversed - readout below 0; 3: altitude - readout above 0; each with the whole block interval on that side, per-view mean over seeds 0 and 1", "lens": LENS,
    "test_images_opened": 0, "changes": ["images stored as uint8 in RAM", "input PNGs already resized to 1600x900", "<cstdint> include if missing",
    "random seed 1 for the second run", "cub::Max replaced by an equal function (FastGS)", "principal point in the projection matrix", "Gaussian centres shifted by the motion during the readout", "starting points rebuilt from the training observations with the cameras of the arm"]}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E16_03_{ARM}_results"), "zip", OUT))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nValidation, 75 views\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
print("\nPSNR by altitude\n" + table[["model", *GROUPS]].round(2).to_string(index=False))
if len(done) == len(SEEDS):
    d = pd.concat([pd.read_csv(OUT / f"{m}_per_view.csv").query("split == 'val'") for m in done])
    d = d.groupby(["group", "frame", "image"], as_index=False)[["PSNR", "SSIM", "LPIPS"]].mean().sort_values(["group", "frame"])
    d["block"] = d["group"] + "_" + (d.groupby("group").cumcount() // 10).astype(str)
    print(f"\n{ARM} - readout (E16.02), per-view mean of the seeds")
    for name, part in (("all altitudes", d), ("without 110 m", d[d["group"] != "110m"])):
        for metric in ("PSNR", "SSIM", "LPIPS"):
            e = part[metric].to_numpy() - BEST.loc[part["image"].str[:-4], metric].to_numpy(); b = pd.DataFrame({"b": part["block"].to_numpy(), "e": e}).groupby("b")["e"].agg(["sum", "count"]).to_numpy()
            s = b[np.random.default_rng(0).integers(0, len(b), (5000, len(b)))].sum(1); lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
            print(f"  {name:14s} {metric:5s} {e.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
print("\nZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
if failed:
    raise RuntimeError(f"Failed: {sorted(failed)}. Send this output; finished trainings are kept in the ZIP.")
say(f"E16.03 {ARM} CELL DONE")
