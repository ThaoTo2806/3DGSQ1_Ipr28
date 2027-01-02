# Cell E22.01 — FULL STUDY: what three ignored camera effects cost a 3DGS model of this flight, alone and together
# GPU T4 x2 | 3DGS-MCMC 30,000 iterations, same options everywhere | validation images only, test images never opened
# Before this cell: R0.01, R0.02b, R0.03b, R0.03, DATA.01. Internet: On. The only Kaggle input is 4px-zeit-images.
# About 6 hours: use "Save Version -> Save & Run All (Commit)", so that the run continues with the browser closed and the files are kept.
PART = "1"      # "1", "2", "3" or "4": one camera set each, four trainings each, four accounts in parallel
#   part 1: both           lens distortion and rolling shutter corrected (cameras of E20.01 "full")
#   part 2: no_distortion  lens distortion ignored from the bundle adjustment on; poses, focal length, principal point and readout time refitted
#   part 3: no_shutter     rolling shutter ignored from the bundle adjustment on; poses and lens refitted
#   part 4: neither        both ignored from the bundle adjustment on; poses, focal length and principal point refitted
# Every camera set is trained with one 3x4 colour matrix per training photo ("_colour") and without ("_plain"), seeds 0 and 1: 2 x 2 x 2 settings x 2 seeds = 16 trainings.
# Every setting is scored on the same original photos. PSNR_fit: after fitting the colours of each render to its photo with one 3x4 matrix (separates brightness from geometry).
# Analysis fixed before the run (PSNR, 75 validation photos, mean of the seeds, bootstrap over blocks of 10 photos in flight order; 7 effects, so every interval is 99.3%):
#   cost of an effect          both_colour minus the setting where only this effect is ignored. It COUNTS if it is >= 0.3 dB, its interval is above 0 and both seeds are above 0.
#   interaction of effects     cost of ignoring them together minus the sum of their single costs (three pairs, one triple). It is REAL if its interval excludes 0 and both seeds have the same sign;
#                              otherwise the text may only say that no interaction was found.
#   The same numbers are reported for PSNR_fit, SSIM and LPIPS, without a decision. One scene only: nothing here is claimed for other scenes.
# Safe to rerun in the same session: finished trainings are skipped.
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
SET = {"1": "both", "2": "no_distortion", "3": "no_shutter", "4": "neither"}[str(PART)]
TODO = [f"{SET}_colour", f"{SET}_plain"]
WORK, TMP, DATA = Path("/kaggle/working"), Path("/tmp/e9_01"), Path("/tmp/e22_01")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E22/E22_01_part{PART}"
MODELS = WORK / f"4px_zeit_E22_01_part{PART}_models"
for p in (OUT, MODELS, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, ITERS, N_POINTS = "cuda", 1600, 900, 30000, 1398805
SMOKE = {"iterations": 900, "densify_until_iter": 650}
SEEDS = [0, 1]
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
VARIANTS = {m: VARIANTS["mcmc"] for m in TODO}
METHODS = [f"{v}_s{s}" for s in SEEDS for v in VARIANTS]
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
for folder, need in ((WORK, 9), (DATA, 8 if (DATA / SET / "scenes.done").is_file() else 12)):
    if shutil.disk_usage(folder).free < need * 2**30:
        raise RuntimeError(f"Need {need} GB free in {folder}.")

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
CALIBS = {
    "both": ([[3282.721115697278, 1923.7664110246067, 1075.2691419828334, -0.018609646253693046, 0.05416510148496582, -0.00011598787036728455, -0.000529253103003234], [3283.2153329585544, 1924.8524295050793, 1073.2238872051475, -0.018889890760735016, 0.05528803666395502, -0.00017475203092797773, -0.00036060047442538064], [3283.5086360524015, 1926.7697871342366, 1074.565146538837, -0.017437734661322802, 0.0526122911192913, -0.00014813168050043123, -0.00016358735415269456], [3289.8472992571365, 1927.6312782217183, 1076.405006016985, -0.01950841022563564, 0.054482569563637846, -0.0002145064065600346, -0.00011220400424257398], [3288.964928338418, 1929.6836622840367, 1073.7143004613197, -0.019313612622233335, 0.054433528110127416, -0.00039067904914037943, 0.00010225887580682135], [3290.4148577251094, 1930.070234781823, 1072.7895903871422, -0.017473983400300177, 0.050791515389967457, -0.0002836516252802161, 6.377379222115959e-05], [3291.0252095902893, 1925.170407967281, 1075.6619559127391, -0.015261939466719693, 0.04501061997431873, -0.00020821294027823623, -0.00047917773286419344]], 0.02768702466136223,
        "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"),
    "no_distortion": ([[3270.26393348198, 1929.4428842781683, 1084.1133809027206, 0.0, 0.0, 0.0, 0.0], [3268.97249555107, 1928.0290922238314, 1083.1437748375618, 0.0, 0.0, 0.0, 0.0], [3268.3870938115324, 1928.4838291816461, 1083.8339151634402, 0.0, 0.0, 0.0, 0.0], [3275.182146454074, 1929.4422938980663, 1082.0760059689626, 0.0, 0.0, 0.0, 0.0], [3272.9659282926245, 1929.2706511607616, 1080.5826226518534, 0.0, 0.0, 0.0, 0.0], [3273.577651221377, 1929.5271639697175, 1077.6963820574283, 0.0, 0.0, 0.0, 0.0], [3273.192803810401, 1928.5039224599543, 1077.4073471483246, 0.0, 0.0, 0.0, 0.0]], 0.028170294869512714,
        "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"),
    "no_shutter": ([[3282.5333920698527, 1925.1534416301213, 1075.2109247492356, -0.018325274715507628, 0.05381175775866293, -8.02953743649843e-05, -0.00039152771251017946], [3283.3280907811627, 1915.0584393250504, 1072.2143075537556, -0.018759095253359465, 0.05523637435380069, -0.00018895434538203238, -0.0013957619930780978], [3283.9093992969347, 1917.1147173764223, 1073.4284769679398, -0.01741281977355259, 0.05261752104045406, -0.00014954840208253377, -0.0011501204508134644], [3290.3860317110093, 1913.729999695877, 1075.437319458799, -0.019121722979582794, 0.05390900150088439, -0.00021158569142091342, -0.0014448916205368934], [3289.301145417631, 1954.2148903013685, 1073.062693736432, -0.017907861146426913, 0.051078936599131285, -0.00039224206497628477, 0.002502492893581685], [3290.1221136491504, 1957.2902521039243, 1073.0316592962547, -0.016268316035116755, 0.04786940882452431, -0.00025758561597858526, 0.0027717833097579843], [3295.649936262747, 1862.9690683634713, 1079.232599642093, -0.012953511429839491, 0.039061596694402394, -6.539264731906313e-05, -0.006524580275746564]], 0.0,
        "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"),
    "neither": ([[3269.971069446184, 1929.2276784886276, 1087.2516021379915, 0.0, 0.0, 0.0, 0.0], [3268.3089897993996, 1927.3141091892392, 1086.3782490501824, 0.0, 0.0, 0.0, 0.0], [3267.329272250452, 1927.055241202068, 1086.4570197630103, 0.0, 0.0, 0.0, 0.0], [3274.139509746904, 1925.944108944682, 1084.206206159354, 0.0, 0.0, 0.0, 0.0], [3271.0724139979175, 1932.6882508402146, 1082.7718430304717, 0.0, 0.0, 0.0, 0.0], [3270.8691888716394, 1933.3285044712402, 1079.4527924493882, 0.0, 0.0, 0.0, 0.0], [3274.2574914990187, 1916.350535852976, 1076.720471149118, 0.0, 0.0, 0.0, 0.0]], 0.0,
        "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"),
}
NAMES_SHA = "2b60b8bef0f3a9e7a73c13f10186e9fc846da4e1a36755fbd4a17f42acfccd65"
if hashlib.sha256("\n".join(poses["image"]).encode()).hexdigest() != NAMES_SHA:
    raise RuntimeError("The order of the images does not match the calibration")
# ---------------------------------------------------------------- 2. cameras, photos and COLMAP scene of one arm
def setup(ARM, DATA, OUT, poses, CALIB):
    cal_pose = np.frombuffer(base64.b64decode(CALIB[2]), "<f4").reshape(-1, 7).astype(float)
    cal_pose[:, :4] /= np.linalg.norm(cal_pose[:, :4], axis=1, keepdims=True)
    def rotations(q):
        a, x, y, z = q.T
        return np.stack([1-2*(y*y+z*z), 2*(x*y-a*z), 2*(x*z+a*y), 2*(x*y+a*z), 1-2*(x*x+z*z), 2*(y*z-a*x), 2*(x*z-a*y), 2*(y*z+a*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
    ROT = rotations(cal_pose[:, :4]); CEN = -np.einsum("nji,nj->ni", ROT, cal_pose[:, 4:])
    old = poses[["qw", "qx", "qy", "qz"]].to_numpy(float); old = rotations(old / np.linalg.norm(old, axis=1, keepdims=True))
    change = np.linalg.norm(CEN + np.einsum("nji,nj->ni", old, poses[["tx", "ty", "tz"]].to_numpy(float)), axis=1)
    say(f"{ARM}: camera positions moved by {np.median(change):.4f} (median), {change.max():.4f} (largest) scene units")
    if change.max() > 3:                                       # a wrong lens moves the cameras along the viewing direction; this only catches mixed-up files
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
        if not (0.84 < a["f"] < 0.87 and abs(a["cx"] - 0.5) < 0.03 and abs(a["cy"] - 0.5) < 0.01):
            raise RuntimeError(f"Unexpected lens {a}")
    (OUT / "distortion.json").write_text(json.dumps(LENS, indent=2)); (OUT / "motion.json").write_text(json.dumps(MOTION))
    say(f"{ARM}: readout {CALIB[1] * 1000:.2f} ms; focal length at 4K by video: " + str({g: round(a["f"] * 3840, 1) for g, a in LENS.items()}))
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
    say(f"{ARM}: photos undistorted")

    # starting points that fit the cameras of this arm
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

    # COLMAP scene: full (519 images)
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
        (OUT / "start_points.json").write_text(json.dumps(START)); say(f"{ARM}: starting points: {START}"); del obs, xyz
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
    say(f"{ARM}: scene ready: {len(train_rows)} training images, {N_POINTS:,} initial points")
    return LENS, len(train_rows)
for p in (DATA / SET, OUT / SET):
    p.mkdir(parents=True, exist_ok=True)
LENS_USED, N_TRAIN = setup(SET, DATA / SET, OUT / SET, poses.copy(), CALIBS[SET])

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
CENTRE, COLOUR = int(os.environ["CENTRE"]), os.environ["COLOUR"] == "1"     # 0: the principal point or the colour matrices are ignored
class LeanCamera(cu.Camera):
    ready, count = False, 0
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if getattr(self, "alpha_mask", None) is not None:              # all ones here; one value is enough
            if not bool((self.alpha_mask == 1).all()):
                raise RuntimeError("Unexpected alpha channel")
            self.alpha_mask = torch.ones(1, 1, 1)
        P = self.projection_matrix.clone()                             # stored transposed
        L = CAM[self.image_name.split("_")[0]]; P[2, 0] += CENTRE * (2 * L["cx"] - 1); P[2, 1] += CENTRE * (2 * L["cy"] - 1)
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
        if not torch.is_grad_enabled() or not COLOUR:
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
if COLOUR == (not EXPO):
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
    L = json.loads(os.environ["CAM"])[g]; FX, PP = L["f"] * W, tuple(int(os.environ["CENTRE"]) * (2 * L[a] - 1) for a in ("cx", "cy"))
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
    if os.environ["COLOUR"] != "1":
        return M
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
        x = torch.cat([img.reshape(3, -1), torch.ones(1, H * W, device=dev)]).double(); y = ref.reshape(3, -1).double()       # one 3x4 colour matrix per photo, least squares
        fit = (torch.linalg.solve(x @ x.T + 1e-6 * torch.eye(4, device=dev, dtype=torch.double), x @ y.T).T @ x).reshape(3, H, W).float().clamp(0, 1)
        r = {"arm": method, "image": p["image"], "group": p["group"], "frame": p["frame"], "split": p["split"],
             "PSNR": (-10 * torch.log10(torch.mean((img - ref) ** 2))).item(),
             "PSNR_pinhole": float(-10 * np.log10(np.mean((np.clip(plain, 0, 1) - np.asarray(UND[k], np.float32) / 255) ** 2))),
             "PSNR_fit": (-10 * torch.log10(torch.mean((fit - ref) ** 2))).item(),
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
    script[n] = DATA / f"e22_01_{n}.py"
    script[n].write_text(text, encoding="utf-8"); shutil.copy(script[n], OUT)

# ---------------------------------------------------------------- 4. run: smoke test, then 30,000 iterations; one method per GPU
RUNNING, STOP = set(), threading.Event()
def ply_of(m):
    return MODELS / m / f"point_cloud/iteration_{ITERS}/point_cloud.ply"

def run(tag, cmd, gpu, cwd, total=None, arm=None):
    """Run one process with a log file; print progress when total is given."""
    if STOP.is_set():
        raise RuntimeError("stopped")
    log = OUT / f"{tag}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", LEARN="0", ARM="affine", LEVELS="{}", CAM=json.dumps(LENS_USED), MOTION_FILE=str(OUT / SET / "motion.json"),
               CENTRE="1", COLOUR=str(int(arm.endswith("_colour"))),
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
        return run(tag, [script["trainer"], CODE, LIB, DATA / f"{tag}_report.json", seed, "-s", DATA / SET / scene, "-m", model_dir,
                         "--iterations", iters, "--resolution", W, "--data_device", "cpu", "--sh_degree", 3, "--lambda_dssim", 0.2,
                         "--save_iterations", iters, "--test_iterations", -1, *VARIANTS[variant], *more], gpu, CODE, iters, variant)
    def score(tag, ply, n_max, folder=OUT):
        run(f"{tag}_render", [script["renderer"], CODE, LIB, METHOD, ply, TMP / f"poses_{SET}.csv", DATA / tag, n_max, W, H], gpu, CODE, arm=variant)
        run(f"{tag}_score", [script["scorer"], REPO, tag, DATA / tag, TMP / f"poses_{SET}.csv", gt_file, DATA / SET / "undistorted_uint8.npy", OUT / SET / "distortion.json", folder / tag, DEV], gpu, REPO, arm=variant)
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
        say(f"gpu{gpu} {m}: smoke test passed ({t:.1f} min); training on {N_TRAIN} images starts")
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
rows = []
for m in done:
    d = pd.read_csv(OUT / f"{m}_per_view.csv"); v = d[d["split"] == "val"]
    if len(v) != 75:
        raise RuntimeError(f"{m}: expected 75 validation views, found {len(v)}")
    rows.append({"arm": m, **v[["PSNR", "PSNR_fit", "SSIM", "LPIPS", "PSNR_pinhole"]].mean().to_dict(), "train_PSNR": d.loc[d["split"] == "train", "PSNR"].mean(), "below_18dB": int((v["PSNR"] < 18).sum()),
                 "gaussians": infos[m]["gaussians"], "train_min": infos[m]["train_minutes"], "peak_GB": infos[m]["peak_GB"], **v.groupby("group")["PSNR"].mean().reindex(GROUPS).to_dict()})
if rows:
    table = pd.DataFrame(rows); table.to_csv(OUT / "E22_01_table.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\nValidation, 75 photos\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
    print("\nPSNR by altitude\n" + table[["arm", *GROUPS]].round(2).to_string(index=False))
    known = {"both_colour_s0": 29.982, "both_plain_s0": 27.721, "no_distortion_colour_s0": 29.605, "no_shutter_colour_s0": 29.607}
    for m, x in zip(table["arm"], table["PSNR"]):
        if m in known: print(f"Check: {m} {x:.3f} dB, the same setting in E20.01 {known[m]:.3f} dB" + ("" if abs(x - known[m]) < 0.15 else "  <-- DIFFERENT, send this output"))
    print("The costs and interactions need the ZIP files of all four parts.")
(OUT / "E22_01_summary.json").write_text(json.dumps({"experiment": f"E22.01 cost of ignored camera effects, part {PART}", "runs": infos, "failed": failed, "lens": LENS_USED, "camera_set": SET,
    "rule": "see the header of the cell: cost >= 0.3 dB, 99.3% block interval above 0 and both seeds above 0; interaction: 99.3% interval excludes 0 and both seeds have the same sign", "test_images_opened": 0}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E22_01_part{PART}_results"), "zip", OUT))
print("\nZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
# models: one ZIP without compression (PLY files hardly shrink), then links and an attempt to start the downloads
packs = [archive]
try:
    pack = WORK / f"4px_zeit_E22_01_part{PART}_models.zip"; files = [(m, ply_of(m)) for m in done]; size = sum(f.stat().st_size for _, f in files)
    if files and shutil.disk_usage(WORK).free > size + 2**30:
        with zipfile.ZipFile(pack, "w", zipfile.ZIP_STORED) as z:
            for m, f in files:
                z.write(f, f"{m}/point_cloud.ply")
        packs.append(pack); print("MODELS ZIP:", pack, f"| {pack.stat().st_size / 2**20:.0f} MiB | SHA256 {sha(pack)}")
    elif files:
        print("Not enough disk for the models ZIP; the models stay in", MODELS)
    from IPython.display import FileLink, Javascript, display
    os.chdir(WORK)                                                         # the links are relative to the notebook folder
    print("Click to download:")
    for f in packs:
        display(FileLink(f.name))
    names = json.dumps([f.name for f in packs])
    display(Javascript("const n=" + names + ";const l=[...document.querySelectorAll('a')];n.forEach((f,i)=>{const a=l.filter(x=>x.textContent.trim()===f).pop();if(a){a.setAttribute('download',f);setTimeout(()=>a.click(),3000*(i+1));}});"))
except Exception as e:                                                     # a download problem must not hide the results
    print("Automatic download not available:", e, "| take the files from the Output panel, folder /kaggle/working")
if failed:
    raise RuntimeError(f"Failed: {sorted(failed)}. Send this output; finished trainings are kept in the ZIP.")
say(f"E22.01 part {PART} CELL DONE")
