# Cell E16.04 — CAMERA REFINED DURING TRAINING, TIED TO THE FLIGHT PATH, against the same refinement left free
# GPU T4 x2 strongly preferred (one training per GPU) | validation images only, test images never opened
# Two independent runs (two accounts in parallel). Both start from the calibration of "altitude" (E16.03, 29.971 dB) and learn a small lens correction per video
# (focal length, principal point) together with the Gaussians. They differ only in the correction of the camera:
#   "tied"   tested: one smooth correction of the flight path per video (cubic spline, one knot every 4 s). The velocity and the turning rate during the readout
#            are not free: they are the rate of change of that corrected path. One readout time for all videos.
#   "free"   control: every photo has its own pose, velocity and turning rate, 12 free numbers, as in E16.03 "learned" but from the calibrated start.
ARM = "tied"      # "tied" or "free"
# New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On. The only Kaggle input is 4px-zeit-images.
# Safe to rerun in the same session: finished trainings are skipped.
#
# Every video has one block of validation photos, 16 to 20 s (450 m: 11 s) from the last training photo to the next, so a learned camera correction cannot be carried into it reliably.
# Each model is therefore scored twice:
#   MAIN        validation camera = calibrated pose and motion + learned lens of its video; no interpolated camera correction
#   SECONDARY   validation camera also gets the learned correction of its neighbours in flight time (both arms alike)
# A validation photo never sets its own colour or camera correction. As in the original SfM, its calibrated pose comes from its own feature points.
# Rules fixed before the run (MAIN score, PSNR on the original photos, per-view mean over seeds 0 and 1, block interval):
#   1. "refinement along the flight path improves the best result" only if tied - altitude is above 0 with an interval above 0.
#   2. "tying the motion to the path is better than free motion" only if tied - free is above 0 with an interval above 0.
#   The idea is kept only if both hold. Also reported: SECONDARY score, without 110 m, each altitude, SSIM, LPIPS, training views.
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
if ARM not in ("tied", "free"):
    raise ValueError(ARM)
WORK, TMP, DATA = Path("/kaggle/working"), Path("/tmp/e9_01"), Path("/tmp/e16_04")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E16/E16_04_{ARM}"
MODELS = WORK / f"4px_zeit_E16_04_{ARM}_models"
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
    "altitude": ([[3282.721115697278, 1923.7664110246067, 1075.2691419828334, -0.018609646253693046, 0.05416510148496582, -0.00011598787036728455, -0.000529253103003234], [3283.2153329585544, 1924.8524295050793, 1073.2238872051475, -0.018889890760735016, 0.05528803666395502, -0.00017475203092797773, -0.00036060047442538064], [3283.5086360524015, 1926.7697871342366, 1074.565146538837, -0.017437734661322802, 0.0526122911192913, -0.00014813168050043123, -0.00016358735415269456], [3289.8472992571365, 1927.6312782217183, 1076.405006016985, -0.01950841022563564, 0.054482569563637846, -0.0002145064065600346, -0.00011220400424257398], [3288.964928338418, 1929.6836622840367, 1073.7143004613197, -0.019313612622233335, 0.054433528110127416, -0.00039067904914037943, 0.00010225887580682135], [3290.4148577251094, 1930.070234781823, 1072.7895903871422, -0.017473983400300177, 0.050791515389967457, -0.0002836516252802161, 6.377379222115959e-05], [3291.0252095902893, 1925.170407967281, 1075.6619559127391, -0.015261939466719693, 0.04501061997431873, -0.00020821294027823623, -0.00047917773286419344]], 0.02768702466136223,
        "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"),
}["altitude"]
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
    m: velocity, turning rate, pose correction (translation, rotation), all in the camera frame, and lens correction (focal length, principal point)."""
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
        if len(m) == 15:
            move = move + m[6:9] + torch.cross(m[None, 9:12].expand_as(X), X, dim=1)
            move = move + torch.cat([X[:, :1] * m[12] + X[:, 2:] * m[13], X[:, 1:2] * m[12] + X[:, 2:] * m[14], torch.zeros_like(X[:, :1])], 1)
        elif len(m) != 6:
            raise RuntimeError(f"Unexpected motion of {name}: {len(m)} numbers")
        self._shift = move @ R.T
    @property
    def get_xyz(self):
        return self._pc.get_xyz + self._shift
    def __getattr__(self, n):
        return getattr(self._pc, n)
EXPO, last = {}, {"n": 0, "opt": None}
REFINE, PARAMS, UNIT, move = os.environ["REFINE"], {}, {}, {"opt": None, "n": 0}
def parameter(key, size, lr):
    """Correction `key`: starts at zero, own Adam group, step lr falling tenfold over the training."""
    if key not in PARAMS:
        PARAMS[key] = torch.nn.Parameter(torch.zeros(size, device=GPU)); group = {"params": [PARAMS[key]], "lr": lr, "first": lr}
        if move["opt"] is None:
            move["opt"] = torch.optim.Adam([group], eps=1e-15)
        else:
            move["opt"].add_param_group(group)
    return PARAMS[key]
def path(video, time):
    """Tied: pose correction (translation / depth, rotation) of the flight path of a video at any time, in seconds. Cubic B-spline, a knot every 4 s."""
    i = math.floor(time / 4); u = time / 4 - i
    weights = ((1 - u) ** 3 / 6, (3 * u ** 3 - 6 * u ** 2 + 4) / 6, (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6, u ** 3 / 6)
    return sum(w * parameter(f"{video}|knot {i + a}", 6, 0.00005) for a, w in enumerate(weights))
def motion_of(name, depth=None, camera=True):
    """15 numbers for Moved: calibrated motion with the learned corrections. camera=False: lens correction only."""
    video, time = name.split("_")[0], int(name.split("_")[1]); key = video if REFINE == "tied" else name
    if key not in UNIT:
        UNIT[key] = depth
    base = torch.tensor(MOTION[name], dtype=torch.float32, device=GPU); V, w, z = base[:3], base[3:], UNIT[key]
    lens = parameter(f"{video}|lens", 3, 0.000002)
    if not camera:
        return torch.cat([base, torch.zeros(6, device=GPU), lens])
    if REFINE == "free":
        a, b = parameter(f"{name}|motion", 6, 0.003), parameter(f"{name}|pose", 6, 0.0002)
        return torch.cat([V + a[:3] * z, w + a[3:], b[:3] * z, b[3:], lens])
    now, before, after = path(video, time), path(video, time - 1), path(video, time + 1)
    change, middle = (after - before) / 2, (after + before) / 2             # the camera turns by w per second, so the neighbours are brought into its frame
    dV = (-change[:3] + torch.linalg.cross(w, middle[:3])) * z + torch.linalg.cross(now[3:], V)
    dw = change[3:] - torch.linalg.cross(w, middle[3:])
    return torch.cat([V + dV, w + dw, now[:3] * z, now[3:], lens])
def all_motions(names_seen):
    """Main: validation photos with the lens correction only. Secondary: also the correction of the neighbours in flight time, both arms alike."""
    main, second = {}, {}
    with torch.no_grad():
        for name in MOTION:
            video, time = name.split("_")[0], int(name.split("_")[1])
            if name in names_seen:
                main[name] = second[name] = motion_of(name).tolist(); continue
            if f"{video}|lens" not in PARAMS:                              # only in the smoke test: video not seen yet
                main[name] = second[name] = MOTION[name] + [0.0] * 9; continue
            main[name] = motion_of(name, 1.0, camera=False).tolist()
            t = sorted((int(n.split("_")[1]), n) for n in names_seen if n.split("_")[0] == video); lo, hi = [q for q in t if q[0] < time][-1:], [q for q in t if q[0] > time][:1]
            own = {n: motion_of(n).cpu() - torch.tensor(MOTION[n] + [0.0] * 9) for _, n in lo + hi}; s = (time - lo[0][0]) / (hi[0][0] - lo[0][0]) if lo and hi else 0.0
            add = (1 - s) * own[lo[0][1]] + s * own[hi[0][1]] if lo and hi else own[(lo or hi)[0][1]]
            second[name] = (torch.tensor(MOTION[name] + [0.0] * 9) + add).tolist()
    return main, second
SEEN = set()
if ARM != "meter":                   # learned brightness: applied to the training render, stepped with its own Adam after every backward pass
    import gaussian_renderer
    official_render, total = gaussian_renderer.render, int(sys.argv[sys.argv.index("--iterations") + 1])
    def render(cam, *a, **k):
        if torch.is_grad_enabled():
            if move["opt"] is not None:                                    # gradient of the previous iteration
                move["opt"].step(); move["opt"].zero_grad(set_to_none=True)
            move["n"] += 1
        depth = None
        if cam.image_name not in SEEN:
            SEEN.add(cam.image_name)
            with torch.no_grad():
                z = (a[0].get_xyz @ cam.world_view_transform[:3, 2:3] + cam.world_view_transform[3, 2]).flatten(); depth = float(z[z > 0].median())
        m = motion_of(cam.image_name, depth)
        for g in move["opt"].param_groups:
            g["lr"] = g["first"] * 0.1 ** min(1.0, move["n"] / total)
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
if not SEEN or not any(float(p.detach().abs().max()) > 0 for p in PARAMS.values()):
    raise RuntimeError("The camera corrections were not used")
main, second = all_motions(SEEN)
if ARM != "meter" and not EXPO:
    raise RuntimeError("The learned brightness was not used")
open(report, "w").write(json.dumps({"peak_GB": torch.cuda.max_memory_allocated() / 2**30 if GPU == "cuda" else 0,
                                     "corrected_cameras": LeanCamera.count, "motion": main, "motion_secondary": second, "corrections": {k: p.detach().cpu().tolist() for k, p in PARAMS.items()}, "units": UNIT, "expo": {k: v.detach().cpu().tolist() for k, v in EXPO.items()}}))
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
learned = json.load(open(out + "_report.json"))["motion_secondary" if out.endswith("_secondary") else "motion"]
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
    m: velocity, turning rate, pose correction (translation, rotation), all in the camera frame, and lens correction (focal length, principal point)."""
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
        if len(m) == 15:
            move = move + m[6:9] + torch.cross(m[None, 9:12].expand_as(X), X, dim=1)
            move = move + torch.cat([X[:, :1] * m[12] + X[:, 2:] * m[13], X[:, 1:2] * m[12] + X[:, 2:] * m[14], torch.zeros_like(X[:, :1])], 1)
        elif len(m) != 6:
            raise RuntimeError(f"Unexpected motion of {name}: {len(m)} numbers")
        self._shift = move @ R.T
    @property
    def get_xyz(self):
        return self._pc.get_xyz + self._shift
    def __getattr__(self, n):
        return getattr(self._pc, n)
def motion_at(k):
    return torch.tensor(learned[stem[k]], dtype=torch.float32, device=DEV)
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
    script[n] = DATA / f"e16_04_{n}.py"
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
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", REFINE=ARM, ARM="affine", LEVELS="{}", CAM=json.dumps(LENS), MOTION_FILE=str(OUT / "motion.json"),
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
        shutil.copy(DATA / f"{m}_smoke_report.json", DATA / f"{m}_smoke_secondary_report.json"); score(f"{m}_smoke_secondary", folder / f"point_cloud/iteration_{n}/point_cloud.ply", 3, DATA)
        shutil.rmtree(folder)
        say(f"gpu{gpu} {m}: smoke test passed ({t:.1f} min); training on {len(train_rows)} images starts")
        minutes = train(m, "full", MODELS / m, ITERS)
        report = json.loads((DATA / f"{m}_report.json").read_text()); (OUT / f"{m}_brightness.json").write_text(json.dumps(report.pop("expo"))); (OUT / f"{m}_motion.json").write_text(json.dumps({n: report.pop(n) for n in ("motion", "motion_secondary", "corrections", "units")}))
        (OUT / f"{m}_trained.json").write_text(json.dumps({"train_minutes": minutes, **report, "sha256": sha(ply_of(m)),
                                                           "ply_MB": ply_of(m).stat().st_size / 2**20}))
    say(f"gpu{gpu} {m}: training done, scoring")
    shutil.copy(DATA / f"{m}_report.json", DATA / f"{m}_secondary_report.json"); score(f"{m}_secondary", ply_of(m), 75)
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
# Reference: "altitude" of E16.03, mean of seeds 0 and 1 per validation photo
BEST = {"110m_0041": (32.7000, 0.93682, 0.11336), "110m_0042": (32.5289, 0.93522, 0.11497), "110m_0043": (32.4730, 0.93414, 0.11353), "110m_0044": (32.3197, 0.93349, 0.11281),
        "110m_0045": (32.1210, 0.93236, 0.11373), "110m_0046": (31.9923, 0.93190, 0.11699), "110m_0047": (31.8989, 0.93082, 0.11702), "110m_0048": (31.7318, 0.93182, 0.11629),
        "110m_0049": (31.5973, 0.93127, 0.11697), "110m_0050": (31.2705, 0.92996, 0.11737), "110m_0051": (31.3101, 0.93038, 0.11696), "110m_0052": (31.2649, 0.92996, 0.11749),
        "110m_0053": (31.3249, 0.92844, 0.11750), "110m_0054": (31.6420, 0.93005, 0.11593), "160m_0035": (29.3973, 0.87917, 0.14675), "160m_0036": (29.2198, 0.87866, 0.14782),
        "160m_0037": (28.8168, 0.87321, 0.15036), "160m_0038": (28.6684, 0.87163, 0.15423), "160m_0039": (28.3421, 0.86612, 0.15841), "160m_0040": (27.9106, 0.86175, 0.16184),
        "160m_0041": (27.5485, 0.85698, 0.16566), "160m_0042": (27.1912, 0.85535, 0.16493), "160m_0043": (26.7449, 0.85155, 0.16586), "160m_0044": (26.6144, 0.85191, 0.16736),
        "160m_0045": (26.8866, 0.85381, 0.16507), "160m_0046": (27.1243, 0.85778, 0.16554), "160m_0047": (27.4268, 0.86148, 0.16423), "200m_0029": (28.4942, 0.89294, 0.13651),
        "200m_0030": (28.3117, 0.89051, 0.13895), "200m_0031": (28.3076, 0.89057, 0.13623), "200m_0032": (28.2393, 0.88926, 0.13674), "200m_0033": (28.4698, 0.89060, 0.13524),
        "200m_0034": (28.7205, 0.89225, 0.13389), "200m_0035": (29.0291, 0.89569, 0.13065), "200m_0036": (29.3298, 0.89822, 0.12868), "200m_0037": (29.5706, 0.90086, 0.12627),
        "200m_0038": (29.7271, 0.90240, 0.12509), "257m_0039": (30.7281, 0.91693, 0.10200), "257m_0040": (30.7143, 0.91519, 0.10444), "257m_0041": (30.8229, 0.91479, 0.10604),
        "257m_0042": (31.0483, 0.91620, 0.10606), "257m_0043": (31.0995, 0.91700, 0.10395), "257m_0044": (31.0883, 0.91811, 0.10579), "257m_0045": (31.1350, 0.91815, 0.10626),
        "257m_0046": (31.3085, 0.92119, 0.10409), "257m_0047": (31.6661, 0.92410, 0.10060), "257m_0048": (31.6997, 0.92514, 0.09821), "350m_0039": (31.6889, 0.92428, 0.09286),
        "350m_0040": (31.5163, 0.92228, 0.09436), "350m_0041": (31.2445, 0.91991, 0.09658), "350m_0042": (31.1431, 0.91914, 0.09863), "350m_0043": (31.1924, 0.91840, 0.10034),
        "350m_0044": (31.3596, 0.91872, 0.10117), "350m_0045": (31.4482, 0.91844, 0.10144), "350m_0046": (31.5280, 0.91957, 0.10247), "350m_0047": (31.6708, 0.92046, 0.10316),
        "350m_0048": (31.8384, 0.92248, 0.10245), "450m_0016": (32.3477, 0.92627, 0.09797), "450m_0017": (31.8569, 0.92281, 0.09753), "450m_0018": (31.8813, 0.92588, 0.09611),
        "450m_0019": (31.5560, 0.92756, 0.09519), "55m_0075": (29.7226, 0.89446, 0.15962), "55m_0076": (29.4737, 0.89193, 0.16474), "55m_0077": (28.9328, 0.89023, 0.16697),
        "55m_0078": (28.5234, 0.89003, 0.16924), "55m_0079": (28.1379, 0.88965, 0.16731), "55m_0080": (27.8445, 0.88844, 0.16673), "55m_0081": (27.7079, 0.88842, 0.16762),
        "55m_0082": (27.5775, 0.89090, 0.16677), "55m_0083": (27.4823, 0.89278, 0.16565), "55m_0084": (27.7550, 0.89563, 0.16220), "55m_0085": (28.1892, 0.89938, 0.16153),
        "55m_0086": (28.5119, 0.90190, 0.15861), "55m_0087": (28.9204, 0.90512, 0.15638), "55m_0088": (29.2199, 0.90735, 0.15461)}
BEST = pd.DataFrame(BEST, index=["PSNR", "SSIM", "LPIPS"]).T
rows = [{"model": "altitude E16.03 (2 seeds)", "train_PSNR": 33.312, "val_PSNR": BEST["PSNR"].mean(), "SSIM": BEST["SSIM"].mean(), "LPIPS": BEST["LPIPS"].mean(),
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
table.to_csv(OUT / "E16_04_table.csv", index=False)
(OUT / "E16_04_summary.json").write_text(json.dumps({"experiment": f"E16.04 refinement along the flight path, {ARM}", "runs": infos, "failed": failed,
    "rule": "MAIN score; 1: tied - altitude above 0; 2: tied - free above 0; both with the whole block interval above 0, per-view mean over seeds 0 and 1", "lens": LENS,
    "test_images_opened": 0, "changes": ["images stored as uint8 in RAM", "input PNGs already resized to 1600x900", "<cstdint> include if missing",
    "random seed 1 for the second run", "cub::Max replaced by an equal function (FastGS)", "principal point in the projection matrix", "Gaussian centres shifted by the motion during the readout", "starting points rebuilt from the training observations with the cameras of the arm"]}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E16_04_{ARM}_results"), "zip", OUT))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nValidation, 75 views\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
print("\nPSNR by altitude\n" + table[["model", *GROUPS]].round(2).to_string(index=False))
for title, end in (("MAIN: calibrated validation cameras + learned lens", ""), ("SECONDARY: learned camera correction carried into the validation block", "_secondary")):
    if len(done) < len(SEEDS):
        break
    d = pd.concat([pd.read_csv(OUT / f"{m}{end}_per_view.csv").query("split == 'val'") for m in done])
    d = d.groupby(["group", "frame", "image"], as_index=False)[["PSNR", "SSIM", "LPIPS"]].mean().sort_values(["group", "frame"])
    d["block"] = d["group"] + "_" + (d.groupby("group").cumcount() // 10).astype(str)
    print(f"\n{title}\n{ARM} - altitude (E16.03), per-view mean of the seeds; {ARM} PSNR {d['PSNR'].mean():.3f}")
    for name, part in (("all altitudes", d), ("without 110 m", d[d["group"] != "110m"])):
        for metric in ("PSNR", "SSIM", "LPIPS"):
            e = part[metric].to_numpy() - BEST.loc[part["image"].str[:-4], metric].to_numpy(); b = pd.DataFrame({"b": part["block"].to_numpy(), "e": e}).groupby("b")["e"].agg(["sum", "count"]).to_numpy()
            s = b[np.random.default_rng(0).integers(0, len(b), (5000, len(b)))].sum(1); lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
            print(f"  {name:14s} {metric:5s} {e.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
print("\nZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
if failed:
    raise RuntimeError(f"Failed: {sorted(failed)}. Send this output; finished trainings are kept in the ZIP.")
say(f"E16.04 {ARM} CELL DONE")
