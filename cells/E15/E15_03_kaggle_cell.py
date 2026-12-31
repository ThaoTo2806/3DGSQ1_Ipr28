# Cell E15.03 — COMPLETE CAMERA: the same trainings again, with the lens distortion that was missing from the pinhole camera
# GPU T4 x2 strongly preferred (one training per GPU) | validation images only, test images never opened
# One method per run; the three runs are independent (three accounts in parallel):
#   "mcmc"    3DGS-MCMC, 2 seeds
#   "fast"    FastGS and FastGS Big, 2 seeds each
#   "kerbl"   Kerbl 3DGS, 2 seeds
METHOD = "mcmc"      # "mcmc", "fast" or "kerbl"
# New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On. The only Kaggle input is 4px-zeit-images.
# Safe to rerun in the same session: finished trainings are skipped.
#
# Why (E15.02): the SfM points of the training images miss their pinhole projection by up to 2.4 px in the corners, with one shape at all altitudes;
# a single radial coefficient k1 describes it to 0.03 px. The photos were never undistorted.
# Only change to E14.01: k1 is fitted here from training images only, and the photos are undistorted before training.
# Main score: the render is distorted with k1 and compared with the ORIGINAL photo, so every view has the same target as in E14.01.
# Second score (PSNR_pinhole): the untouched render against the undistorted photo.
# Rule fixed before the run: "the correction helps method X" only if new - E14.01 (main score, per-view mean over seeds 0 and 1) is above 0 with a
#   block interval above 0, and the second score is also above E14.01. This repairs the data; it is not a new method.
import hashlib, io, json, os, re, shutil, subprocess, sys, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import numpy as np
import pandas as pd
import torch
from PIL import Image
from plyfile import PlyData, PlyElement


T0 = time.time()
WORK, TMP, DATA = Path("/kaggle/working"), Path("/tmp/e9_01"), Path("/tmp/e15_03")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E15/E15_03_{METHOD}"
MODELS = WORK / f"4px_zeit_E15_03_{METHOD}_models"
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
METHODS = [f"{v}_s{s}" for v in VARIANTS for s in SEEDS]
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
# Runs the official train.py; the only change to the cameras is the principal point. Training images are kept as uint8 (same values: uint8 / 255) to save RAM.
import json, os, random, runpy, sys, types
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

PP = json.loads(os.environ["PP_NDC"])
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
sys.argv = [code + "/train.py"] + sys.argv[5:]
runpy.run_path(sys.argv[0], run_name="__main__")
if not LeanCamera.count:
    raise RuntimeError("The corrected cameras were not used")
open(report, "w").write(json.dumps({"peak_GB": torch.cuda.max_memory_allocated() / 2**30 if GPU == "cuda" else 0,
                                     "corrected_cameras": LeanCamera.count, "pp_ndc": PP}))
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
FX = 0.853690 * W
poses = pd.read_csv(poses_csv)
rows = np.concatenate([np.flatnonzero(poses["split"] == "val"), np.flatnonzero(poses["split"] == "train")[::9]])[:int(n_max)]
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
render = gaussian_renderer.render_fastgs if method == "fast" else gaussian_renderer.render
pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
extra = {"mult": 0.5} if method == "fast" else {}         # official rendering default
bg = torch.zeros(3, device=DEV)
images = np.lib.format.open_memmap(out + ".npy", mode="w+", dtype=np.float32, shape=(len(rows), 3, H, W))
with torch.no_grad():
    for i, k in enumerate(rows):
        r = poses.iloc[k]
        q = np.array([r.qw, r.qx, r.qy, r.qz], float); w, x, y, z = q / np.linalg.norm(q)
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        view = torch.tensor(getWorld2View2(R.T, np.array([r.tx, r.ty, r.tz], float))).transpose(0, 1).to(DEV)
        cam = SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view,
                              full_proj_transform=view @ proj, camera_center=view.inverse()[3, :3])
        images[i] = render(cam, model, pipe, bg, **extra)["render"].cpu().numpy()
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
    script[n] = DATA / f"e15_03_{n}.py"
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
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", PP_NDC=json.dumps(PP),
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
        run(f"{tag}_render", [script["renderer"], CODE, LIB, METHOD, ply, TMP / "poses.csv", DATA / tag, n_max, W, H], gpu, CODE)
        run(f"{tag}_score", [script["scorer"], REPO, tag, DATA / tag, TMP / "poses.csv", gt_file, und_file, OUT / "distortion.json", folder / tag, DEV], gpu, REPO)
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
        report = json.loads((DATA / f"{m}_report.json").read_text())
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
# Reference rows, same 75 views and photos: E14.01, pinhole camera without distortion, mean of 2 seeds
OLD = {"FastGS": (27.086, 0.847, 0.178, 26.57, 26.19, 26.28, 26.31, 28.83, 29.44, 26.35),
       "FastGS Big": (27.110, 0.855, 0.149, 26.35, 26.53, 25.82, 27.06, 28.56, 29.65, 26.16),
       "3DGS-MCMC": (27.261, 0.862, 0.152, 26.55, 26.33, 25.72, 27.20, 29.38, 29.82, 26.50),
       "Kerbl 3DGS": (23.711, 0.778, 0.219, 26.84, 24.72, 24.87, 19.11, 13.95, 29.77, 26.25)}
rows = [{"model": f"E14.01 {n}", "val_PSNR": r[0], "SSIM": r[1], "LPIPS": r[2], **dict(zip(GROUPS, r[3:]))} for n, r in OLD.items()]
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
table.to_csv(OUT / "E15_03_table.csv", index=False)
(OUT / "E15_03_summary.json").write_text(json.dumps({"experiment": f"E15.03 lens distortion corrected, {METHOD}", "runs": infos, "failed": failed,
    "rule": "correction helps X only if new - E14.01 > 0 with block interval above 0 (PSNR, original photos) and PSNR_pinhole is also above E14.01", "pp_ndc": PP, "lens": LENS,
    "test_images_opened": 0, "changes": ["images stored as uint8 in RAM", "input PNGs already resized to 1600x900", "<cstdint> include if missing",
    "random seed 1 for the second run", "cub::Max replaced by an equal function (FastGS)", "principal point in the projection matrix", "photos undistorted with k1 fitted on training observations"]}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E15_03_{METHOD}_results"), "zip", OUT))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nValidation, 75 views\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
print("\nPSNR by altitude\n" + table[["model", *GROUPS]].round(2).to_string(index=False))
print("\nZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
if failed:
    raise RuntimeError(f"Failed: {sorted(failed)}. Send this output; finished trainings are kept in the ZIP.")
say(f"E15.03 {METHOD} CELL DONE")
