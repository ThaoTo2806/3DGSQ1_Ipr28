# Cell E15.01 — ARE EXPOSURE AND VIEW DEPENDENCE CONFUSED? 3DGS-MCMC with three ways of handling the brightness of each video
# GPU T4 x2 strongly preferred (one training per GPU) | validation images only, test images never opened
# Three independent runs (three accounts in parallel):
#   "tie"     tested idea: one level per video, measured BEFORE training from points that two videos see along nearly the same ray
#             (view dependence cancels), then fixed; training photos are divided by it, renders multiplied by it
#   "video"   usual alternative: one gain per video and colour, learned together with the Gaussians
#   "affine"  usual alternative: 3x4 exposure matrix per image, learned as in Kerbl 3DGS (rate 0.01 to 0.001); a validation view gets the
#             matrix interpolated over the frame number between the two training images around it
ARM = "tie"      # "tie", "video" or "affine"
# New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On. The only Kaggle input is 4px-zeit-images.
# Safe to rerun in the same session: finished trainings are skipped.
#
# Everything else is the 3DGS-MCMC run of E14.01 (correct principal point), which is the reference "base".
# A validation photo is never used to set its own brightness: only the video it belongs to (and its frame number, "affine") is used.
# Rules fixed before the run (validation, per-view mean over seeds 0 and 1, block interval):
#   1. "tie improves 3DGS-MCMC" only if tie - base is above 0 with an interval above 0.
#   2. "measuring is better than learning" only if tie - video AND tie - affine are above 0 with intervals above 0. Without rule 2 there is no new contribution.
#   The same differences without 110 m, where most of the possible gain is, are reported next to them.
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
if ARM not in ("tie", "video", "affine"):
    raise ValueError(ARM)
WORK, TMP, DATA = Path("/kaggle/working"), Path("/tmp/e9_01"), Path("/tmp/e15_01")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E15/E15_01_{ARM}"
MODELS = WORK / f"4px_zeit_E15_01_{ARM}_models"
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

# ---------------------------------------------------------------- 2. COLMAP scenes: full (519 images)
# Images are lossless PNGs of the exact 1600x900 pixels that the Kerbl loader produces from the 4K files.
# Reason: both old loaders keep every decoded 4K image in RAM (about 13 GB per process).
train_rows = np.flatnonzero(poses["split"] == "train")
SCENES = {"full": train_rows}
if not (DATA / "scenes.done").is_file():
    (DATA / "images").mkdir(exist_ok=True)
    gt = np.load(gt_file, mmap_mode="r")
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

# ---------------------------------------------------------------- 2b. brightness level of each video, from training images only
def video_levels():
    """The same SfM point seen by two videos along nearly the same ray: view dependence cancels, the ratio is the difference in exposure."""
    def q2r(q):
        w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
        return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                         2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
    R, video = q2r(poses[["qw", "qx", "qy", "qz"]].to_numpy(float)), poses["group"].map(GROUPS.index).to_numpy()
    ids, GT = {int(poses["image_id"].iloc[k]): k for k in train_rows}, np.load(gt_file, mmap_mode="r")
    cx, cy, f = W / 2 * (1 + PP[0]), H / 2 * (1 + PP[1]), 0.853690 * W
    rays, logs, pts, own = [], [], [], []
    with zipfile.ZipFile(data_zip) as z:
        member = {m.lower().replace("\\", "/"): m for m in z.namelist()}
        with z.open(member["sparse/images.txt"]) as g:
            lines = (l for l in g if not l.lstrip(b"\xef\xbb\xbf").startswith(b"#"))
            for head in lines:
                body = next(lines, b"")
                k = ids.get(int(head.split(None, 1)[0]))
                if k is None:                                  # validation, test, buffer and excluded images are skipped
                    continue
                a = np.array(body.split(), dtype=np.float64).reshape(-1, 3); a = a[a[:, 2] >= 0]
                xy, img = a[:, :2] * W / 3840, np.asarray(GT[k]).mean(2, dtype=np.float32)
                x, y = (np.clip(xy[:, i].astype(int), 2, n - 3) for i, n in ((0, W), (1, H)))
                v = sum(img[y + dy, x + dx] for dy in range(-2, 3) for dx in range(-2, 3)) / 25
                ok = (v > 12) & (v < 243)
                d = np.c_[(xy[ok, 0] - cx) / f, (xy[ok, 1] - cy) / f, np.ones(ok.sum())] @ R[k]
                rays.append((d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)); logs.append(np.log(v[ok]))
                pts.append(a[ok, 2].astype(np.int64)); own.append(np.full(ok.sum(), k))
    if len(own) != len(train_rows):
        raise RuntimeError(f"Observations of {len(own)} training images, expected {len(train_rows)}")
    ray, lv, pt, k_ = np.concatenate(rays), np.concatenate(logs), np.concatenate(pts), np.concatenate(own)
    rng, parts = np.random.default_rng(0), []
    for _ in range(ROUNDS):
        o = np.lexsort((rng.random(len(pt)), pt)); a, b = o[:-1], o[1:]
        m = (pt[a] == pt[b]) & (video[k_[a]] != video[k_[b]]); a, b = a[m], b[m]
        ang = np.degrees(np.arccos(np.clip((ray[a] * ray[b]).sum(1), -1, 1))); m = ang < 10; a, b = a[m], b[m]
        s = k_[a] > k_[b]; a, b = np.where(s, b, a), np.where(s, a, b)
        parts.append(pd.DataFrame({"i": k_[a], "j": k_[b], "d": lv[a] - lv[b], "ang": ang[m]}))
    p = pd.concat(parts)
    for limit in (3, 5, 10):                                   # smallest angle that still links every video but the highest one
        q = p[p["ang"] < limit].groupby(["i", "j"])["d"].agg(["median", "size"]).reset_index(); q = q[q["size"] >= 10]
        vi, vj, link = video[q["i"]], video[q["j"]], np.eye(len(GROUPS), dtype=int)
        for a in range(len(GROUPS)):
            for b in range(len(GROUPS)):
                n = ((vi == a) & (vj == b)) | ((vi == b) & (vj == a)); link[a, b] |= int(n.sum() >= 10)
        reach = np.linalg.matrix_power(link, len(GROUPS))[0] > 0
        if reach[:6].all():
            break
    else:
        raise RuntimeError("The videos are not linked by common points")
    A = np.zeros((len(q), len(GROUPS))); A[np.arange(len(q)), vi] += 1; A[np.arange(len(q)), vj] -= 1
    y, w, r = q["median"].to_numpy(), np.sqrt(np.minimum(q["size"].to_numpy(float), 500)), np.ones(len(q))
    for _ in range(30):                                        # robust least squares
        c = np.linalg.lstsq(A * (w * r)[:, None], y * w * r, rcond=None)[0]; r = 1 / np.sqrt(np.maximum(1, np.abs(y - A @ c) / 0.03))
    for i in np.flatnonzero(~reach):                           # a video without common rays takes the level of the nearest altitude below
        c[i] = c[i - 1]
    n = np.bincount(video[train_rows], minlength=len(GROUPS)); c -= (c * n).sum() / n.sum()
    return {"level": dict(zip(GROUPS, c.round(5).tolist())), "angle_limit": limit, "image_pairs": len(q), "points": int(q["size"].sum()), "linked": reach.tolist()}
if not (OUT / "levels.json").is_file():
    (OUT / "levels.json").write_text(json.dumps(video_levels(), indent=2))
LEVELS = json.loads((OUT / "levels.json").read_text())
if max(map(abs, LEVELS["level"].values())) > 0.5:
    raise RuntimeError(f"Implausible levels: {LEVELS}")
say(f"brightness level of each video (natural log): {LEVELS}")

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

PP, ARM, LEVEL = json.loads(os.environ["PP_NDC"]), os.environ["ARM"], json.loads(os.environ["LEVELS"])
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
        x = self._bytes.to(GPU if self.ready else "cpu").float() / 255.0
        return x * math.exp(-LEVEL[self.image_name.split("_")[0]]) if ARM == "tie" and self.ready else x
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
EXPO, last = {}, {"n": 0, "opt": None}
if ARM != "tie":                   # learned brightness: applied to the training render, stepped with its own Adam after every backward pass
    import gaussian_renderer
    official_render, total = gaussian_renderer.render, int(sys.argv[sys.argv.index("--iterations") + 1])
    def render(cam, *a, **k):
        out = official_render(cam, *a, **k)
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
if ARM != "tie" and not EXPO:
    raise RuntimeError("The learned brightness was not used")
open(report, "w").write(json.dumps({"peak_GB": torch.cuda.max_memory_allocated() / 2**30 if GPU == "cuda" else 0,
                                     "corrected_cameras": LeanCamera.count, "expo": {k: v.detach().cpu().tolist() for k, v in EXPO.items()}, "pp_ndc": PP}))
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
ARM, LEVEL, expo = os.environ["ARM"], json.loads(os.environ["LEVELS"]), json.load(open(out + "_report.json"))["expo"]
stem = [n.rsplit(".", 1)[0] for n in poses["image"]]
def brightness(k):
    """3x4 colour matrix of view k. A validation view uses its video or its neighbours in flight time, never its own photo."""
    g, M = poses["group"].iloc[k], np.eye(3, 4)
    if ARM == "tie":
        return M * np.exp(LEVEL[g])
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
images = np.lib.format.open_memmap(out + ".npy", mode="w+", dtype=np.float32, shape=(len(rows), 3, H, W))
with torch.no_grad():
    for i, k in enumerate(rows):
        r = poses.iloc[k]
        q = np.array([r.qw, r.qx, r.qy, r.qz], float); w, x, y, z = q / np.linalg.norm(q)
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        view = torch.tensor(getWorld2View2(R.T, np.array([r.tx, r.ty, r.tz], float))).transpose(0, 1).to(DEV)
        cam = SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view,
                              full_proj_transform=view @ proj, camera_center=view.inverse()[3, :3])
        img, M = render(cam, model, pipe, bg, **extra)["render"], torch.tensor(brightness(k), dtype=torch.float32, device=DEV)
        images[i] = (torch.einsum("ij,jhw->ihw", M[:, :3], img) + M[:, 3, None, None]).cpu().numpy()
images.flush()
alpha = model.get_opacity[:, 0]
open(out + ".json", "w").write(json.dumps({"rows": rows.tolist(), "gaussians": len(alpha), "alpha_below_0.005": int((alpha < 0.005).sum())}))
'''
SCORER = r'''
# Same metric code as the other experiments (Kerbl SSIM and LPIPS-VGG). The render is clamped to [0, 1] for every method,
# as the Kerbl renderer does by itself; PSNR_raw is the value without clamping.
import json, sys
repo, method, renders, poses_csv, gt_file, out, dev = sys.argv[1:]
sys.path.insert(0, repo)
import numpy as np
import pandas as pd
import torch
from PIL import Image
from utils.loss_utils import ssim
from lpipsPyTorch.modules.lpips import LPIPS
poses, info = pd.read_csv(poses_csv), json.load(open(renders + ".json"))
imgs, GT = np.load(renders + ".npy", mmap_mode="r"), np.load(gt_file, mmap_mode="r")
lpips, rows, shown = LPIPS("vgg", "0.1").to(dev).eval(), [], set()
with torch.no_grad():
    for i, k in enumerate(info["rows"]):
        p = poses.iloc[k]
        raw = torch.from_numpy(np.array(imgs[i])).to(dev)
        img = raw.clamp(0, 1)
        ref = torch.from_numpy(np.array(GT[k])).to(dev).permute(2, 0, 1).float() / 255
        r = {"arm": method, "image": p["image"], "group": p["group"], "frame": p["frame"], "split": p["split"],
             "PSNR": (-10 * torch.log10(torch.mean((img - ref) ** 2))).item(),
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
    script[n] = DATA / f"e15_01_{n}.py"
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
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", PP_NDC=json.dumps(PP), ARM=ARM, LEVELS=json.dumps(LEVELS["level"]),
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
        run(f"{tag}_score", [script["scorer"], REPO, tag, DATA / tag, TMP / "poses.csv", gt_file, folder / tag, DEV], gpu, REPO)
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
        report = json.loads((DATA / f"{m}_report.json").read_text()); (OUT / f"{m}_brightness.json").write_text(json.dumps(report.pop("expo")))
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
# Reference: the same training without any brightness handling
OLD = {"3DGS-MCMC (E14.01, 2 seeds)": (27.261, 0.862, 0.152, 26.55, 26.33, 25.72, 27.2, 29.38, 29.82, 26.5)}
rows = [{"model": f"base {n}", "val_PSNR": r[0], "SSIM": r[1], "LPIPS": r[2], **dict(zip(GROUPS, r[3:]))} for n, r in OLD.items()]
for m in done:
    for tag in [m]:
        d, i = pd.read_csv(OUT / f"{tag}_per_view.csv"), infos[m]
        v = d[d["split"] == "val"]
        if len(v) != 75:
            raise RuntimeError(f"{tag}: expected 75 validation views, found {len(v)}")
        rows.append({"model": tag, "val_PSNR": v["PSNR"].mean(), "SSIM": v["SSIM"].mean(), "LPIPS": v["LPIPS"].mean(), "PSNR_raw": v["PSNR_raw"].mean(),
                     "train_PSNR": d.loc[d["split"] == "train", "PSNR"].mean(), "gaussians": i["gaussians"],
                     "below_18dB": int((v["PSNR"] < 18).sum()), "train_min": i["train_minutes"], "peak_GB": i["peak_GB"],
                     **v.groupby("group")["PSNR"].mean().reindex(GROUPS).to_dict()})
table = pd.DataFrame(rows)
table.to_csv(OUT / "E15_01_table.csv", index=False)
(OUT / "E15_01_summary.json").write_text(json.dumps({"experiment": f"E15.01 brightness of each video, {ARM}", "runs": infos, "failed": failed,
    "rule": "1: tie - base; 2: tie - video and tie - affine; each above 0 with block interval above 0, per-view mean over seeds 0 and 1", "levels": LEVELS, "pp_ndc": PP,
    "test_images_opened": 0, "changes": ["images stored as uint8 in RAM", "input PNGs already resized to 1600x900", "<cstdint> include if missing",
    "random seed 1 for the second run", "cub::Max replaced by an equal function (FastGS)", "principal point in the projection matrix"]}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E15_01_{ARM}_results"), "zip", OUT))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nValidation, 75 views\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
print("\nPSNR by altitude\n" + table[["model", *GROUPS]].round(2).to_string(index=False))
print("\nZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
if failed:
    raise RuntimeError(f"Failed: {sorted(failed)}. Send this output; finished trainings are kept in the ZIP.")
say(f"E15.01 {ARM} CELL DONE")
