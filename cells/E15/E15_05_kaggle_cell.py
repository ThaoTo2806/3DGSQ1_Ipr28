# Cell E15.05 — PPISP (NVIDIA, CVPR 2026) on 3DGS-MCMC: the strongest published competitor of the metered exposure of E15.04
# GPU T4 x2 strongly preferred (one training per GPU) | validation images only, test images never opened
# One account, one run. New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On. The only Kaggle input is 4px-zeit-images.
# Safe to rerun in the same session: finished trainings are skipped.
#
# PPISP is the official code (github.com/nv-tlabs/ppisp, pinned commit) with its default settings: exposure and colour per photo, vignetting and camera
# response per camera. As in the paper: 30,000 iterations together with 3DGS-MCMC, then 5,000 iterations for its controller with everything else frozen.
# The controller predicts the exposure of a new view from its rendered image. Recorded exposure enters PPISP only there, so one training gives three results:
#   "none"   new views get no exposure or colour correction (paper: "w/o ctrl.")
#   "ctrl"   the controller sees the rendered image only (paper: "w/ ctrl.")
#   "meta"   the controller also gets the recorded exposure (paper: Table 3, metadata)
# Everything else is the 3DGS-MCMC run of E15.03 (undistorted photos), which is the reference "base". No validation photo is ever used for a correction.
# Rules fixed before the run (validation, PSNR on the original photos, per-view mean over seeds 0 and 1, block interval):
#   1. "PPISP improves 3DGS-MCMC on this flight" only if a variant - base (E15.03) is above 0 with an interval above 0.
#   2. "metered exposure is better than PPISP" only if meter (E15.04) - none, - ctrl AND - meta are all above 0 with intervals above 0.
#   The same differences without 110 m are reported next to them. The exposure recovered by PPISP against the recorded one is descriptive, without a rule.
import hashlib, io, json, os, re, shutil, subprocess, sys, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import numpy as np
import pandas as pd
import torch
from PIL import Image
from plyfile import PlyData, PlyElement


METHOD, ARM, T0 = "mcmc", "ppisp", time.time()
MODES = ["none", "ctrl", "meta"]
WORK, TMP, DATA = Path("/kaggle/working"), Path("/tmp/e9_01"), Path("/tmp/e15_05")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E15/E15_05_{ARM}"
MODELS = WORK / f"4px_zeit_E15_05_{ARM}_models"
for p in (OUT, MODELS, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, ITERS, N_POINTS = "cuda", 1600, 900, 30000, 1398805
CTRL_ITERS = 5000                                          # iterations of the PPISP controller after the 30,000
PPISP_REPO = ("https://github.com/nv-tlabs/ppisp.git", "a247368047651db2e03e6f97a36e4f5bebbe5c5f")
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

# ---------------------------------------------------------------- 1b. radial distortion from the SfM observations of the training images
def fit_distortion():
    with zipfile.ZipFile(data_zip) as z:
        member = {m.lower().replace("\\", "/"): m for m in z.namelist()}
        rows = [l.split() for l in io.TextIOWrapper(z.open(member["sparse/cameras.txt"]), "utf-8-sig") if l.strip() and not l.startswith("#")]
        cam = {tuple(c[2:]) for c in rows if int(c[0]) in set(poses["camera_id"])}
        if len(cam) != 1:
            raise RuntimeError(f"Expected one camera for all views, found {len(cam)}")
        cam = [float(a) for a in cam.pop()]; cw, ch, f, cx, cy = cam[0], cam[1], cam[2], cam[-2], cam[-1]
        pid, xyz = [], []
        with z.open(member["sparse/points3d.txt"]) as g:
            for l in g:
                c = l.split(None, 4)
                if len(c) >= 4 and not c[0].lstrip(b"\xef\xbb\xbf").startswith(b"#"):
                    pid.append(int(c[0])); xyz.append((float(c[1]), float(c[2]), float(c[3])))
        pid, xyz = np.array(pid), np.array(xyz); o = np.argsort(pid); pid, xyz = pid[o], xyz[o]
        train = {int(r.image_id): r for r in poses[poses["split"] == "train"].itertuples()}
        und, off = [], []                                      # normalised pinhole position, and observation minus that position
        with z.open(member["sparse/images.txt"]) as g:
            lines = (l for l in g if not l.lstrip(b"\xef\xbb\xbf").startswith(b"#"))
            for line in lines:
                body = next(lines, b""); p = train.get(int(line.split(None, 1)[0]))
                if p is None:                                  # validation, test, buffer and excluded images are skipped
                    continue
                a = np.array(body.split(), dtype=np.float64).reshape(-1, 3); a = a[a[:, 2] >= 0]
                i = np.clip(np.searchsorted(pid, a[:, 2].astype(np.int64)), 0, len(pid) - 1); a, i = a[pid[i] == a[:, 2]], i[pid[i] == a[:, 2]]
                qw, x, y, s = np.array([p.qw, p.qx, p.qy, p.qz], float) / np.linalg.norm([p.qw, p.qx, p.qy, p.qz])
                R = np.array([[1-2*(y*y+s*s), 2*(x*y-qw*s), 2*(x*s+qw*y)], [2*(x*y+qw*s), 1-2*(x*x+s*s), 2*(y*s-qw*x)], [2*(x*s-qw*y), 2*(y*s+qw*x), 1-2*(x*x+y*y)]])
                X = xyz[i] @ R.T + [p.tx, p.ty, p.tz]; q = X[:, 2] > 0; u = X[q, :2] / X[q, 2:]
                und.append(u); off.append((a[q, :2] - [cx, cy]) / f - u)
    if len(und) != len(train):
        raise RuntimeError(f"Observations of {len(und)} training images, expected {len(train)}")
    u, e = np.concatenate(und), np.concatenate(off); r2 = (u ** 2).sum(1); b = u * r2[:, None]; k, px = 0.0, f * W / cw
    for _ in range(30):                                        # robust least squares; weight falls with the error above 0.5 px
        w = 1 / np.maximum(1, np.linalg.norm(e - k * b, axis=1) * px / 0.5); k = float((w[:, None] * b * e).sum() / (w[:, None] * b * b).sum())
    size = lambda c: float(np.median(np.linalg.norm(e - c * b, axis=1)) * px)
    return {"k1": k, "observations": len(u), "error_px_before": size(0), "error_px_after": size(k), "corner_px": float(k * np.hypot(cw / 2, ch / 2) ** 3 / f ** 2 * W / cw), "f": f / cw, "cx": cx / cw, "cy": cy / ch}
if not (OUT / "distortion.json").is_file():
    (OUT / "distortion.json").write_text(json.dumps(fit_distortion(), indent=2))
LENS = json.loads((OUT / "distortion.json").read_text())
say(f"lens: {LENS}")
if not 0.005 < LENS["k1"] < 0.0085 or LENS["error_px_after"] >= LENS["error_px_before"]:
    raise RuntimeError("k1 differs from E15.02 (0.0066). Send this output.")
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
                if size != (w, h):
                    size = (w, h); f, cx, cy = LENS["f"] * w, LENS["cx"] * w, LENS["cy"] * h
                    x, y = np.meshgrid((np.arange(w) + 0.5 - cx) / f, (np.arange(h) + 0.5 - cy) / f); s = 1 + LENS["k1"] * (x * x + y * y)
                    mx, my = (x * s * f + cx - 0.5).astype(np.float32), (y * s * f + cy - 0.5).astype(np.float32)
                ug[k] = np.array(Image.fromarray(cv2.remap(a, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)).resize((W, H)))
    split_rows(range(len(poses)), undistort)
    ug.flush(); del ug
    und_done.write_text("ok")
say("photos undistorted")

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
        cams, pts = {}, []
        for line in io.TextIOWrapper(z.open(member["sparse/cameras.txt"]), "utf-8-sig"):
            f = line.split()
            if not f or f[0].startswith("#"):
                continue
            p = f[4:] if f[1] == "PINHOLE" else [f[4], *f[4:]]        # SIMPLE_PINHOLE: fx = fy = f
            if f[1] not in ("PINHOLE", "SIMPLE_PINHOLE") or len(p) != 4:
                raise RuntimeError(f"Unexpected camera line: {line[:80]}")
            cams[int(f[0])] = " ".join([f[0], "PINHOLE", f[2], f[3], *p])
        for line in io.TextIOWrapper(z.open(member["sparse/points3d.txt"]), "utf-8-sig"):
            f = line.split(None, 7)
            if f and not f[0].startswith("#"):
                pts.append(f[1:7])
    if len(pts) != N_POINTS:
        raise RuntimeError(f"Expected {N_POINTS:,} initial points, found {len(pts):,}")
    a = np.array(pts, dtype=np.float64); del pts
    v = np.zeros(len(a), dtype=[(n, "f4") for n in ("x", "y", "z", "nx", "ny", "nz")] + [(n, "u1") for n in ("red", "green", "blue")])
    for i, n in enumerate(("x", "y", "z", "red", "green", "blue")):
        v[n] = a[:, i]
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
    used = {tuple(cams[int(i)].split()[2:]) for i in poses["camera_id"]}
    if len(used) != 1:
        raise RuntimeError(f"Expected one camera for all views, found {len(used)}")
    cw, ch, _, _, cx, cy = map(float, used.pop())
    (DATA / "pp.json").write_text(json.dumps([2 * cx / cw - 1, 2 * cy / ch - 1]))        # offset in normalised image coordinates
    (DATA / "scenes.done").write_text("ok")
PP = json.loads((DATA / "pp.json").read_text())
if not 0 < max(map(abs, PP)) < 0.02:
    raise RuntimeError(f"Unexpected principal point offset {PP}")
say(f"principal point offset at {W}x{H}: ({PP[0] * W / 2:.3f}, {PP[1] * H / 2:.3f}) px, now used in training and evaluation")
say(f"scene ready: {len(train_rows)} training images, {N_POINTS:,} initial points")

# ---------------------------------------------------------------- 2b. brightness of each photo from the recorded camera settings
# -1000 x ln(ISO x exposure time / aperture^2) at the moment of each train/val image, from the camera record inside the videos (frame number:value)
METER = {
    "55m": "47:5462 48:5424 49:5413 50:5413 51:5413 52:5413 53:5413 54:5413 55:5413 56:5413 57:5413 58:5413 59:5413 60:5413 61:5413 62:5413 63:5413 64:5413 65:5413 66:5424 67:5462 68:5462 69:5463 70:5469 71:5519 75:5526 76:5575 77:5575 78:5575 79:5576 80:5577 81:5585 82:5637 83:5637 84:5637 85:5637 86:5637 87:5637 88:5637 92:5637 93:5637 94:5637 95:5637 96:5637 97:5637 98:5637 99:5637 100:5637 101:5637 102:5620 103:5582 104:5577 105:5576 106:5576 107:5576 108:5575 109:5575 110:5575 111:5575 112:5575 113:5575 114:5576 115:5582 116:5637 117:5638 118:5638 119:5638 120:5639 121:5644 122:5645 123:5655 124:5704 125:5705 126:5705 127:5706 128:5713 129:5772 130:5773 131:5773 132:5762 133:5706 134:5705 135:5705 136:5655 137:5655 138:5655 139:5650 140:5638 161:5464 162:5465 163:5515 164:5516 165:5577 166:5577 167:5577 168:5577 169:5577 170:5577 171:5577 172:5577 173:5577 174:5577 175:5535 176:5528 177:5522 178:5516 179:5515 180:5515 181:5515 182:5515 183:5471 184:5465 185:5464",
    "110m": "14:5773 15:5773 16:5773 17:5773 18:5773 19:5773 20:5773 21:5773 22:5773 23:5702 24:5701 25:5701 26:5701 27:5701 28:5701 29:5701 30:5701 31:5701 32:5701 33:5701 34:5706 35:5656 36:5639 37:5639 41:5577 42:5544 43:5515 44:5515 45:5520 46:5471 47:5464 48:5464 49:5421 50:5408 51:5408 52:5408 53:5408 54:5408 58:5408 59:5409 60:5417 61:5419 62:5449 63:5464 64:5464 65:5465 66:5465 67:5465 68:5471 69:5471 70:5471 71:5471 72:5471 73:5471 74:5471 75:5471 76:5471 77:5471 78:5471 79:5471 80:5471 81:5473 82:5498 83:5520 84:5520 85:5520 86:5520 87:5520 88:5520 89:5520 90:5520 91:5520 92:5520 93:5520 94:5520 95:5520 96:5520 97:5520 98:5465 99:5464 100:5464 101:5464 102:5464 103:5412 104:5408 125:5365 126:5384 127:5408 128:5409 129:5464 130:5464 131:5465 132:5520 133:5515 134:5515 135:5528 136:5577 137:5577 138:5595 139:5638 140:5639 141:5645 142:5705 143:5705 144:5702 145:5713 146:5713 147:5701 148:5705",
    "160m": "9:5329 10:5316 11:5315 12:5271 13:5232 14:5225 15:5225 16:5192 17:5186 18:5186 19:5153 20:5147 21:5117 22:5107 23:5107 24:5107 25:5075 26:5067 27:5034 28:5034 29:5001 30:5000 31:5000 35:4999 36:4999 37:4999 38:4999 39:4999 40:4999 41:4999 42:4999 43:4999 44:5000 45:5033 46:5034 47:5068 51:5107 52:5107 53:5107 54:5107 55:5107 56:5107 57:5107 58:5107 59:5107 60:5107 61:5107 62:5107 63:5107 64:5107 65:5107 66:5090 67:5074 68:5068 69:5068 70:5034 71:5034 72:5034 73:5033 74:5018 75:5003 76:5000 77:4985 78:4966 79:4966 80:4966 81:4966 82:4966 83:4966 84:4966 85:4966 86:4966 87:4966 88:4966 89:4966 90:4966 91:4966 92:4969 93:5000 94:5000 114:5316 115:5316 116:5317 117:5317 118:5324 119:5462 120:5462 121:5462 122:5462 123:5462 124:5412 125:5462 126:5411 127:5411 128:5411 129:5411 130:5411 131:5367 132:5361 133:5361 134:5361 135:5360",
    "200m": "8:4648 9:4648 10:4646 11:4647 12:4646 13:4646 14:4646 15:4646 16:4646 17:4647 18:4647 19:4647 20:4647 21:4647 22:4647 23:4647 24:4647 25:4647 29:4555 30:4638 31:4639 32:4700 33:4768 34:4768 35:4785 36:4836 37:4835 38:4836 42:5020 43:5082 44:4913 45:5137 46:5137 47:5137 48:5137 49:5137 50:5138 51:5155 52:5221 53:5218 54:5227 55:5238 56:5311 57:5306 58:5306 59:5306 60:5312 61:5318 62:5324 63:5330 64:5335 65:5335 66:5335 67:5335 68:5335 69:5326 70:5307 71:5307 72:5306 73:5311 74:5310 75:5231 76:5216 77:5220 78:5144 95:4924 96:4828 97:4700 98:4700 99:4879 100:4867 101:4861 102:4805 103:4761 104:4759 105:4755 106:4748 107:4748 108:4747 109:4735 110:4698 111:4698 112:4698",
    "257m": "18:4805 19:4805 20:4805 21:4805 22:4810 23:4700 24:4700 25:4700 26:4700 27:4701 28:4701 29:4924 30:4929 31:4935 32:4935 33:4935 34:4935 35:4935 39:4990 40:4990 41:4991 42:4999 43:5060 44:5059 45:5061 46:5121 47:5134 48:5136 52:5228 53:5244 54:5311 55:5308 56:5306 57:5307 58:5310 59:5313 60:5326 61:5330 62:5407 63:5405 64:5405 65:5406 66:5331 67:5310 68:5310 69:5310 70:5308 71:5225 72:5218 73:5216 74:5216 75:5216 76:5100 77:4998 78:4998 79:4998 80:4998 81:4997 82:4997 83:4997 84:4938 85:4929 86:4924 87:4915 104:4698 105:4698 106:4748 107:4748 108:4749 109:4762 110:4766 111:4805 112:4805 113:4806 114:4638 115:4701 116:4699 117:4644 118:4638 119:4638 120:4690 121:4805",
    "350m": "20:4935 21:4935 22:4988 23:4991 24:4991 25:4989 26:4989 27:5011 28:5061 29:5062 30:5070 31:5137 32:5137 33:5148 34:5219 35:5217 39:5309 40:5309 41:5306 42:5309 43:5310 44:5310 45:5310 46:5310 47:5310 48:5310 52:5229 53:5223 54:5223 55:5216 56:5216 57:5216 58:5221 59:5221 60:4998 61:4998 62:4997 63:4997 64:4960 65:4938 66:4932 67:4921 68:4915 69:4914 70:4914 71:4841 72:4777 73:4768 74:4700 75:4861 76:4806 77:4805 78:4805 79:4750 80:4751 81:4751 82:4751 83:4749 84:4763 85:4811 102:4811 103:4748 104:4669 105:4700 106:4700 107:4701 108:4701 109:4701 110:4701 111:4924 112:4924 113:4924 114:4924 115:4929 116:4929 117:4929",
    "450m": "7:4835 8:5059 9:5059 10:5059 11:5059 12:5059 16:5065 17:5065 18:5065 19:5065 23:5016 24:4991 25:4991 26:4991 27:4949 28:4924 29:4882 30:4861 31:4914 32:4699 33:4769 34:4755 35:4749 46:4768 47:4824 48:4835 49:4835 50:4836 51:5059",
}
meter = {f"{g}_{int(a.split(':')[0]):04d}": -int(a.split(":")[1]) / 1000 for g, s in METER.items() for a in s.split()}
stems = [Path(n).stem for n in poses["image"]]
if set(stems) != set(meter):
    raise RuntimeError("The exposure table does not match the images")
centre = np.mean([meter[stems[k]] for k in train_rows])
PRIOR = {n: round((meter[n] - centre) / float(np.log(2)), 5) for n in stems}       # recorded exposure in stops (log2), as PPISP uses it
FRAMES = [stems[k] for k in train_rows]
(OUT / "recorded_stops.json").write_text(json.dumps(PRIOR))
say("recorded exposure in stops, mean by video: " + str(pd.Series(PRIOR).groupby(lambda n: n.split("_")[0]).mean().reindex(GROUPS).round(2).to_dict()))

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
        extra = CODE / "submodules/ppisp"
        subprocess.run(["git", "clone", "-q", PPISP_REPO[0], str(extra)], check=True)
        subprocess.run(["git", "-C", str(extra), "checkout", "-q", PPISP_REPO[1]], check=True)
        from torch.utils.cpp_extension import CUDA_HOME
        gpu = torch.cuda.get_device_properties(0)
        env = dict(os.environ, CUDA_HOME=str(CUDA_HOME), MAX_JOBS="4", TORCH_CUDA_ARCH_LIST=f"{gpu.major}.{gpu.minor}")
        for package in [*packages, "ppisp"]:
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
    names = [module, "ppisp"]
    probe = f"import sys, importlib; sys.path.insert(0, {str(LIB)!r}); import torch\nfor n in {names!r}:\n    f = importlib.import_module(n).__file__; assert f.startswith({str(LIB)!r}), f"
    subprocess.run([sys.executable, "-c", probe], check=True)
    # PPISP without corrections must return the image; one stop must double it; its gradient must match a finite difference
    check = f"""import sys; sys.path.insert(0, {str(LIB)!r}); import torch; from ppisp import PPISP, PPISPConfig
torch.manual_seed(0); p = PPISP(1, 3, PPISPConfig(use_controller=False)); x = torch.rand(18, 32, 3, device={DEV!r}) * 0.4 + 0.05; f = lambda: p(x, camera_idx=0, frame_idx=1)
a = float((f() - x).abs().max()); y = f().square().mean(); y.backward(); g = float(p.exposure_params.grad[1])
with torch.no_grad():
    p.exposure_params[1] = 0.05; u = f().square().mean(); p.exposure_params[1] = -0.05; d = float(u - f().square().mean()) / 0.1
    p.exposure_params[1] = 1.0; b = float((f() - 2 * x).abs().max())
print("PPISP self-test: identity error %.1e, one-stop error %.1e, gradient %.4f against %.4f" % (a, b, g, d)); assert a < 5e-3 and b < 1e-2 and abs(g - d) < 0.02 * abs(d)"""
    subprocess.run([sys.executable, "-c", check], check=True)
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise RuntimeError(f"{title}: unexpected commit {head}")
    head = subprocess.check_output(["git", "-C", str(CODE / "submodules/ppisp"), "rev-parse", "HEAD"], text=True).strip()
    if head != PPISP_REPO[1]:
        raise RuntimeError(f"PPISP: unexpected commit {head}")
    (DATA / "built").write_text("ok")
    say(f"{title}: commit {commit[:7]}, PPISP {head[:7]}, extensions built")
if METHOD != "kerbl":                                                    # Kerbl: repository and extensions of R0.01-R0.03
    prepare()

TRAINER = r'''
# Runs the official train.py with the official PPISP module on the training renders, then trains the PPISP controller.
# The only change to the cameras is the principal point. Training images are kept as uint8 (same values: uint8 / 255) to save RAM.
import copy, json, os, random, runpy, sys, types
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

PP, PRIOR, CTRL = json.loads(os.environ["PP_NDC"]), json.loads(os.environ["PRIOR"]), int(os.environ["CTRL_ITERS"])
FRAME = {n: i for i, n in enumerate(json.loads(os.environ["FRAMES"]))}
class LeanCamera(cu.Camera):
    ready, count = False, 0
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if getattr(self, "alpha_mask", None) is not None:              # all ones here; one value is enough
            if not bool((self.alpha_mask == 1).all()):
                raise RuntimeError("Unexpected alpha channel")
            self.alpha_mask = torch.ones(1, 1, 1)
        P = self.projection_matrix.clone()                             # stored transposed
        P[2, 0] += PP[0]; P[2, 1] += PP[1]
        self.projection_matrix, self.full_proj_transform = P, self.world_view_transform @ P
        LeanCamera.count += 1
        self.ready = True
    @property
    def original_image(self):
        return self._bytes.to(GPU if self.ready else "cpu").float() / 255.0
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
import gaussian_renderer
from ppisp import PPISP, PPISPConfig
official_render, total = gaussian_renderer.render, int(sys.argv[sys.argv.index("--iterations") + 1])
S = {"pp": None, "n": 0, "cams": {}}
def isp(img, **k):
    return S["pp"](img.permute(1, 2, 0).contiguous(), camera_idx=0, **k).permute(2, 0, 1)
def render(cam, *a, **k):
    out = official_render(cam, *a, **k)
    if not torch.is_grad_enabled():
        return out
    if S["pp"] is None:
        with torch.random.fork_rng():                                  # the random numbers of the official run stay the same
            torch.manual_seed(1000 + seed)
            S["pp"] = PPISP(1, len(FRAME), PPISPConfig(controller_activation_ratio=total / (total + CTRL)))
        S["opt"] = S["pp"].create_optimizers(); S["sched"] = S["pp"].create_schedulers(S["opt"], total + CTRL)
        S["pp"]._controller_activation_step = total                    # exact, free of rounding
    else:                                                              # finish the previous iteration: PPISP regularisation, then its optimizers
        S["pp"].get_regularization_loss().backward()
        for o in S["opt"]:
            o.step(); o.zero_grad(set_to_none=True)
        S["sched"][0].step()
    S["n"] += 1; S["cams"][cam.image_name] = cam; S["args"] = a
    return {**out, "render": isp(out["render"], frame_idx=FRAME[cam.image_name])}
gaussian_renderer.render = render
sys.argv = [code + "/train.py"] + sys.argv[5:]
runpy.run_path(sys.argv[0], run_name="__main__")
if not LeanCamera.count:
    raise RuntimeError("The corrected cameras were not used")
pp = S["pp"]
if pp is None or S["n"] != total or set(S["cams"]) != set(FRAME):
    raise RuntimeError(f"PPISP was used in {S['n']} of {total} iterations on {len(S['cams'])} of {len(FRAME)} photos")
expo = {n: float(pp.exposure_params[i]) for n, i in FRAME.items()}

# Controller stage: scene and all other PPISP parameters frozen; both controllers start equal and see the same photos in the same order
from utils.loss_utils import l1_loss, ssim
for o in S["opt"]:
    o.zero_grad(set_to_none=True)
S["sched"][0].step()
if pp._ppisp_scheduler.last_epoch != total:
    raise RuntimeError("The controller stage does not start at the right step")
S["args"][0].optimizer = None                                          # the Gaussians are final; free the memory of their optimizer
if GPU == "cuda":
    torch.cuda.empty_cache()
before = {n: p.detach().clone() for n, p in pp.named_parameters() if not n.startswith("controllers")}
C = {"ctrl": pp.controllers, "meta": copy.deepcopy(pp.controllers)}
A = {v: torch.optim.Adam(m.parameters(), lr=pp.config.controller_lr, eps=pp.config.controller_eps, betas=pp.config.controller_betas) for v, m in C.items()}
stack, mean = [], {v: 0.0 for v in C}
for it in range(1, CTRL + 1):
    stack = stack or random.sample(sorted(S["cams"]), len(S["cams"]))
    name = stack.pop(); cam = S["cams"][name]
    with torch.no_grad():
        img = official_render(cam, *S["args"])["render"]
    gt = cam.original_image
    for v in C:
        pp.controllers = C[v]
        out = isp(img, frame_idx=FRAME[name], exposure_prior=torch.tensor([PRIOR[name]], device=GPU) if v == "meta" else None)
        loss = 0.8 * l1_loss(out, gt) + 0.2 * (1.0 - ssim(out, gt))
        loss.backward(); A[v].step(); A[v].zero_grad(set_to_none=True); mean[v] += loss.item()
    if it % 1000 == 0 or it == CTRL:
        print(f"controller {it}/{CTRL}, mean loss " + ", ".join(f"{v} {x / it:.4f}" for v, x in mean.items()), flush=True)
if any(not torch.equal(before[n], p) for n, p in pp.named_parameters() if n in before):
    raise RuntimeError("Frozen PPISP parameters changed")
states = {}
for v in C:
    pp.controllers = C[v]; states[v] = {n: t.detach().cpu().clone() for n, t in pp.state_dict().items()}
torch.save(states, report + ".pt")
open(report, "w").write(json.dumps({"peak_GB": torch.cuda.max_memory_allocated() / 2**30 if GPU == "cuda" else 0,
                                     "corrected_cameras": LeanCamera.count, "expo": expo, "vignetting": pp.vignetting_params.tolist(), "crf": pp.crf_params.tolist(), "pp_ndc": PP}))
'''
RENDERER = r'''
# Renders validation views (and 1/9 of the training views) with the official renderer of the method; float32, not clamped.
import json, os, sys
from types import SimpleNamespace
code, lib, mode, states, ply, poses_csv, out, n_max, W, H = sys.argv[1:]
sys.path[:0] = [lib, code]
import numpy as np
import pandas as pd
import torch
import scene
from scene.gaussian_model import GaussianModel
import gaussian_renderer
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2
from ppisp import PPISP, ppisp_apply
W, H = int(W), int(H)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FX = 0.853690 * W
poses = pd.read_csv(poses_csv)
rows = np.concatenate([np.flatnonzero(poses["split"] == "val"), np.flatnonzero(poses["split"] == "train")[::9]])
rows = rows if int(n_max) > 100 else rows[[0, 1, -1]]             # smoke test: two validation views and one training view
model = GaussianModel(3)
model.load_ply(ply)
model.active_sh_degree = 3
fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
PP = json.loads(os.environ["PP_NDC"])
proj[2, 0] += PP[0]; proj[2, 1] += PP[1]
p = torch.tensor([1.5, -0.7, 4.0, 1.0], device=DEV) @ proj           # check: a point lands at f * X / Z + principal point
want = (FX * 1.5 / 4 + W / 2 * (1 + PP[0]), FX * -0.7 / 4 + H / 2 * (1 + PP[1]))
got = ((p[0] / p[3] + 1) * W / 2, (p[1] / p[3] + 1) * H / 2)
if max(abs(float(g) - w) for g, w in zip(got, want)) > 0.01:
    raise RuntimeError(f"Projection check failed: {got} instead of {want}")
render = gaussian_renderer.render
pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
bg = torch.zeros(3, device=DEV)
PRIOR, FRAME = json.loads(os.environ["PRIOR"]), {n: i for i, n in enumerate(json.loads(os.environ["FRAMES"]))}
pp = PPISP.from_state_dict(torch.load(states, map_location=DEV)["ctrl" if mode == "none" else mode])
stem = [n.rsplit(".", 1)[0] for n in poses["image"]]
def isp(img, name):
    """Training views use their own learned values. A validation view uses the controller (rendered image, recorded exposure) or no correction."""
    img = img.permute(1, 2, 0).contiguous()
    if name in FRAME:
        out = ppisp_apply(pp.exposure_params, pp.vignetting_params, pp.color_params, pp.crf_params, img, None, W, H, 0, FRAME[name])
    elif mode == "none":
        out = ppisp_apply(torch.zeros(1, device=DEV), pp.vignetting_params, torch.zeros(1, 8, device=DEV), pp.crf_params, img, None, W, H, 0, 0)
    else:
        out = pp(img, camera_idx=0, frame_idx=-1, exposure_prior=torch.tensor([PRIOR[name]], device=DEV) if mode == "meta" else None)
    return out.permute(2, 0, 1)
images = np.lib.format.open_memmap(out + ".npy", mode="w+", dtype=np.float32, shape=(len(rows), 3, H, W))
with torch.no_grad():
    for i, k in enumerate(rows):
        r = poses.iloc[k]
        q = np.array([r.qw, r.qx, r.qy, r.qz], float); w, x, y, z = q / np.linalg.norm(q)
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        view = torch.tensor(getWorld2View2(R.T, np.array([r.tx, r.ty, r.tz], float))).transpose(0, 1).to(DEV)
        cam = SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view,
                              full_proj_transform=view @ proj, camera_center=view.inverse()[3, :3])
        images[i] = isp(render(cam, model, pipe, bg)["render"], stem[k]).cpu().numpy()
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
H, W = GT.shape[1:3]; f, cx, cy = L["f"] * W, L["cx"] * W, L["cy"] * H
xd, yd = np.meshgrid((np.arange(W) + 0.5 - cx) / f, (np.arange(H) + 0.5 - cy) / f); x, y = xd, yd
for _ in range(20):                                            # pinhole position seen by each pixel of the original photo
    s = 1 + L["k1"] * (x * x + y * y); x, y = xd / s, yd / s
mx, my = (x * f + cx - 0.5).astype(np.float32), (y * f + cy - 0.5).astype(np.float32)
lpips, rows, shown = LPIPS("vgg", "0.1").to(dev).eval(), [], set()
with torch.no_grad():
    for i, k in enumerate(info["rows"]):
        p = poses.iloc[k]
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
    script[n] = DATA / f"e15_05_{n}.py"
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
    ctrl = str(30 if "_smoke" in tag else CTRL_ITERS)
    env = dict(os.environ, CTRL_ITERS=ctrl, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", PP_NDC=json.dumps(PP), PRIOR=json.dumps(PRIOR), FRAMES=json.dumps(FRAMES),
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
    def score(tag, ply, states, n_max, folder=OUT):
        for mode in MODES:
            t = f"{tag}_{mode}"
            run(f"{t}_render", [script["renderer"], CODE, LIB, mode, states, ply, TMP / "poses.csv", DATA / t, n_max, W, H], gpu, CODE)
            run(f"{t}_score", [script["scorer"], REPO, t, DATA / t, TMP / "poses.csv", gt_file, und_file, OUT / "distortion.json", folder / t, DEV], gpu, REPO)
            (DATA / f"{t}.npy").unlink()
        info = json.loads((DATA / f"{t}.json").read_text()); info.pop("rows")
        return info
    if (OUT / f"{m}_done.json").is_file() and ply_of(m).is_file():
        say(f"{m}: already finished"); return
    if not (OUT / f"{m}_trained.json").is_file() or not ply_of(m).is_file():
        n, folder = SMOKE["iterations"], DATA / f"{m}_smoke_model"
        t = train(f"{m}_smoke", "full", folder, n, "--densify_until_iter", SMOKE["densify_until_iter"])
        score(f"{m}_smoke", folder / f"point_cloud/iteration_{n}/point_cloud.ply", DATA / f"{m}_smoke_report.json.pt", 3, DATA)
        shutil.rmtree(folder)
        say(f"gpu{gpu} {m}: smoke test passed ({t:.1f} min); training on {len(train_rows)} images starts")
        minutes = train(m, "full", MODELS / m, ITERS)
        report = json.loads((DATA / f"{m}_report.json").read_text()); (OUT / f"{m}_exposure.json").write_text(json.dumps(report.pop("expo")))
        shutil.copy(DATA / f"{m}_report.json.pt", MODELS / m / "ppisp.pt"); shutil.copy(MODELS / m / "ppisp.pt", OUT / f"{m}_ppisp.pt")
        (OUT / f"{m}_trained.json").write_text(json.dumps({"train_minutes": minutes, **report, "sha256": sha(ply_of(m)),
                                                           "ply_MB": ply_of(m).stat().st_size / 2**20}))
    say(f"gpu{gpu} {m}: training done, scoring")
    info = {"method": SOURCE[0], "variant": variant, "seed": int(seed), "commit": SOURCE[2], "options": [str(o) for o in VARIANTS[variant]],
            "ppisp_commit": PPISP_REPO[1], "controller_iterations": CTRL_ITERS, **score(m, ply_of(m), MODELS / m / "ppisp.pt", 9999), **json.loads((OUT / f"{m}_trained.json").read_text())}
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
# Reference: 3DGS-MCMC of E14.01 (photos not undistorted). The base of the rules is 3DGS-MCMC of E15.03.
OLD = {"3DGS-MCMC (E14.01, 2 seeds)": (27.261, 0.862, 0.152, 26.55, 26.33, 25.72, 27.2, 29.38, 29.82, 26.5)}
rows = [{"model": f"base {n}", "val_PSNR": r[0], "SSIM": r[1], "LPIPS": r[2], **dict(zip(GROUPS, r[3:]))} for n, r in OLD.items()]
for m in done:
    for tag in [f"{m}_{mode}" for mode in MODES]:
        d, i = pd.read_csv(OUT / f"{tag}_per_view.csv"), infos[m]
        v = d[d["split"] == "val"]
        if len(v) != 75:
            raise RuntimeError(f"{tag}: expected 75 validation views, found {len(v)}")
        rows.append({"model": tag, "val_PSNR": v["PSNR"].mean(), "SSIM": v["SSIM"].mean(), "LPIPS": v["LPIPS"].mean(), "PSNR_pinhole": v["PSNR_pinhole"].mean(), "PSNR_raw": v["PSNR_raw"].mean(),
                     "train_PSNR": d.loc[d["split"] == "train", "PSNR"].mean(), "gaussians": i["gaussians"],
                     "below_18dB": int((v["PSNR"] < 18).sum()), "train_min": i["train_minutes"], "peak_GB": i["peak_GB"],
                     **v.groupby("group")["PSNR"].mean().reindex(GROUPS).to_dict()})
table = pd.DataFrame(rows)
table.to_csv(OUT / "E15_05_table.csv", index=False)
(OUT / "E15_05_summary.json").write_text(json.dumps({"experiment": "E15.05 PPISP on 3DGS-MCMC", "runs": infos, "failed": failed,
    "rule": "1: PPISP variant - E15.03 MCMC; 2: E15.04 meter - none, - ctrl and - meta; each above 0 with block interval above 0, per-view mean over seeds 0 and 1", "pp_ndc": PP, "lens": LENS,
    "test_images_opened": 0, "changes": ["images stored as uint8 in RAM", "input PNGs already resized to 1600x900", "<cstdint> include if missing",
    "random seed 1 for the second run", "principal point in the projection matrix"]}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E15_05_{ARM}_results"), "zip", OUT))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nValidation, 75 views\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
print("\nPSNR by altitude\n" + table[["model", *GROUPS]].round(2).to_string(index=False))
print("\nExposure learned by PPISP against the recorded exposure, training photos (slope in stops per stop; inside = after removing the mean of each video)")
for m in done:
    e = pd.DataFrame({"y": json.loads((OUT / f"{m}_exposure.json").read_text())}); e["x"] = pd.Series(PRIOR); g = e.index.str.split("_").str[0]
    for label, q in (("all", e - e.mean()), ("inside", e - e.groupby(g).transform("mean"))):
        s = (q.x * q.y).sum() / (q.x ** 2).sum()
        print(f"  {m} {label:6s} slope {s:.3f}  R2 {(s * q.x * q.y).sum() / max((q.y ** 2).sum(), 1e-12):.3f}  learned sd {q.y.std():.3f}, recorded sd {q.x.std():.3f}")
print("\nZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
if failed:
    raise RuntimeError(f"Failed: {sorted(failed)}. Send this output; finished trainings are kept in the ZIP.")
say(f"E15.05 {ARM} CELL DONE")
