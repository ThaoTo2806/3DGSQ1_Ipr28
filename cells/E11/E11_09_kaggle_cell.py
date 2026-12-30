# Cell E11.09 — SPARSE FLIGHT: 3DGS-MCMC and FastGS trained on 1/2 or 1/4 of the images, then the frozen recipe on top
# GPU T4 x2 strongly preferred (one seed per GPU) | validation images only, test images never opened
# Four independent runs, one per (METHOD, KEEP); four accounts in parallel are fine:
METHOD = "mcmc"        # "mcmc" or "fast"
KEEP = 4               # 2 = every 2nd training image of each altitude (264 images), 4 = every 4th (137 images)
# New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On. The only Kaggle input is 4px-zeit-images.
# Safe to rerun in the same session: finished trainings and arms are skipped.
#
# Question: with the full set, neither method fails on this scene and the recipe has nothing to repair (E9.11). Does that change with fewer images?
#   base      official code, 30,000 iterations on the kept images only
#   ours      the recipe of E9.06, every constant unchanged; flight path interpolated from the kept images only
#   control   deletes exactly as many Gaussians as ours at every step, ranking from training cameras only, no loss
# Initial points: SfM points seen by at least two kept images. Poses: the joint SfM, as everywhere else. Same 75 validation images.
# Rules fixed before the run, per (METHOD, KEEP), per-view mean over two seeds, block interval:
#   1. "the recipe improves X at this density" only if ours - control is above 0 with an interval above 0.
#   2. "ours is above X at this density" only if rule 1 holds and ours - base is above 0 with an interval above 0.
#   3. "the flight path helps recent methods when images are sparse" only if rules 1 and 2 hold for BOTH methods at the same KEEP.
#   All four runs are reported whatever the result, with the same differences without 200 m and 257 m next to them. No other density is tried.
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
WORK, TMP, DATA = Path("/kaggle/working"), Path("/tmp/e9_01"), Path(f"/tmp/e11_09_{METHOD}")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E11/E11_09_{METHOD}_keep{KEEP}"
MODELS = WORK / f"4px_zeit_E11_09_{METHOD}_keep{KEEP}_models"
if METHOD not in ("mcmc", "fast") or KEEP not in (2, 4):
    raise RuntimeError("METHOD must be mcmc or fast, KEEP must be 2 or 4")
SCENE = DATA / f"keep{KEEP}"                               # scene, pose table and temporary files of this density
for p in (OUT, MODELS, TMP, DATA, SCENE):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, ITERS, N_POINTS = "cuda", 1600, 900, 30000, 1398805
FX, FT_ITERS, K, TAU, ARMS = 0.853690 * W, 5000, 1000, 0.03, ["ours", "control"]            # frozen recipe
SMOKE = {"iterations": 900, "densify_until_iter": 650}
SEEDS = [0, 1]                                             # seed 0 is the unmodified official run
# title, repository, commit, folder of train.py, extensions to build, rasterizer module
SOURCE = {
          "mcmc": ("3DGS-MCMC", "https://github.com/ubc-vision/3dgs-mcmc.git", "7b4fc9f76a1c7b775f69603cb96e70f80c7e6d13",
                   ".", ["diff-gaussian-rasterization"], "diff_gaussian_rasterization"),
          "fast": ("FastGS", "https://github.com/fastgs/FastGS.git", "44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f",
                   ".", ["diff-gaussian-rasterization_fastgs", "fused-ssim"], "diff_gaussian_rasterization_fastgs")}[METHOD]
# Options of each variant, from the repositories. Everything not listed keeps the official default.
VARIANTS = {
            "mcmc": {"mcmc": ["--cap_max", 2619486, "--init_type", "sfm"]},                                           # Kerbl seed 0 count
            "fast": {"fast": ["--densification_interval", 500, "--checkpoint_iterations", -1]}}[METHOD]              # train_base.sh
METHODS = [f"{v}_s{s}" for v in VARIANTS for s in SEEDS]
CODE, LIB = DATA / "code" / SOURCE[3], DATA / "lib"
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
for g in GROUPS:                                           # thin each altitude by capture order, always keeping its first and last image
    rows = np.flatnonzero((poses["split"] == "train") & (poses["group"] == g))
    rows = rows[np.argsort(poses["frame"].to_numpy()[rows])]
    kept = np.unique(np.r_[0:len(rows):KEEP, len(rows) - 1])
    poses.loc[np.delete(rows, kept), "split"] = "unused"
if (poses["split"] == "train").sum() != {2: 264, 4: 137}[KEEP]:
    raise RuntimeError(f"Unexpected number of kept images: {poses['split'].value_counts().to_dict()}")
POSES = SCENE / "poses.csv"
poses.to_csv(POSES, index=False)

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

# ---------------------------------------------------------------- 2. COLMAP scene of the kept images
# Images are lossless PNGs of the exact 1600x900 pixels that the Kerbl loader produces from the 4K files.
# Reason: both old loaders keep every decoded 4K image in RAM (about 13 GB per process).
train_rows = np.flatnonzero(poses["split"] == "train")
SCENES = {"scene": train_rows}
kept_ids = set(poses["image_id"].iloc[train_rows].astype(int))
if not (SCENE / "scenes.done").is_file():
    (SCENE / "images").mkdir(exist_ok=True)
    gt = np.load(gt_file, mmap_mode="r")
    def write(rows):
        for k in rows:
            Image.fromarray(np.array(gt[k])).save(SCENE / "images" / (Path(poses["image"].iloc[k]).stem + ".png"), compress_level=1)
    split_rows(train_rows, write)
    with zipfile.ZipFile(data_zip) as z:
        member = {m.lower().replace("\\", "/"): m for m in z.namelist()}
        cams, pts, total = {}, [], 0
        for line in io.TextIOWrapper(z.open(member["sparse/cameras.txt"]), "utf-8-sig"):
            f = line.split()
            if not f or f[0].startswith("#"):
                continue
            p = f[4:] if f[1] == "PINHOLE" else [f[4], *f[4:]]        # SIMPLE_PINHOLE: fx = fy = f
            if f[1] not in ("PINHOLE", "SIMPLE_PINHOLE") or len(p) != 4:
                raise RuntimeError(f"Unexpected camera line: {line[:80]}")
            cams[int(f[0])] = " ".join([f[0], "PINHOLE", f[2], f[3], *p])
        for line in io.TextIOWrapper(z.open(member["sparse/points3d.txt"]), "utf-8-sig"):
            f = line.split()
            if f and not f[0].startswith("#"):
                total += 1
                if len(kept_ids & set(map(int, f[8::2]))) >= 2:       # same rule as the altitude splits (E10.03)
                    pts.append(f[1:7])
    if total != N_POINTS or len(pts) < 0.1 * N_POINTS:
        raise RuntimeError(f"Expected {N_POINTS:,} SfM points and at least a tenth of them kept, found {total:,} and {len(pts):,}")
    a = np.array(pts, dtype=np.float64); del pts
    v = np.zeros(len(a), dtype=[(n, "f4") for n in ("x", "y", "z", "nx", "ny", "nz")] + [(n, "u1") for n in ("red", "green", "blue")])
    for i, n in enumerate(("x", "y", "z", "red", "green", "blue")):
        v[n] = a[:, i]
    for s, rows in SCENES.items():
        sparse = SCENE / s / "sparse/0"; sparse.mkdir(parents=True, exist_ok=True)
        link = SCENE / s / "images"
        if not link.exists():
            link.symlink_to(SCENE / "images")
        t = poses.iloc[rows]
        with open(sparse / "images.txt", "w") as g:
            for r in t[["image_id", "qw", "qx", "qy", "qz", "tx", "ty", "tz", "camera_id", "image"]].itertuples(index=False):
                g.write(" ".join(str(c) for c in r[:-1]) + f" {Path(r[-1]).stem}.png\n\n")     # empty observation line: not used
        (sparse / "cameras.txt").write_text("\n".join(cams[int(c)] for c in sorted(set(t["camera_id"]))) + "\n")
        PlyData([PlyElement.describe(v, "vertex")]).write(str(sparse / "points3D.ply"))
    (SCENE / "scenes.done").write_text(str(len(a)))
N_INIT = int((SCENE / "scenes.done").read_text())
say(f"scene ready: {len(train_rows)} training images, {N_INIT:,} of {N_POINTS:,} initial points")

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
prepare()

TRAINER = r'''
# Runs the unmodified official train.py. Training images are kept as uint8 (same values: uint8 / 255) to save RAM.
import json, random, runpy, sys, types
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

class LeanCamera(cu.Camera):
    ready = False
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if getattr(self, "alpha_mask", None) is not None:              # all ones here; one value is enough
            if not bool((self.alpha_mask == 1).all()):
                raise RuntimeError("Unexpected alpha channel")
            self.alpha_mask = torch.ones(1, 1, 1)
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
open(report, "w").write(json.dumps({"peak_GB": torch.cuda.max_memory_allocated() / 2**30 if GPU == "cuda" else 0}))
'''
RENDERER = r'''
# Renders validation views (and 1/9 of the training views) with the official renderer of the method; float32, not clamped.
import json, sys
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
# Recipe of E9.06, same text as in E9.11 and E9.12.
RECIPE = r'''
import importlib.util, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

cfg, split, arm = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], sys.argv[3]
tag = f"{split}_{arm}"
FAST = cfg["method"] == "fast"
# Metrics come from the Kerbl repo. A 3DGS-MCMC model is an ordinary 3DGS model and uses the Kerbl renderer; FastGS uses its own.
sys.path.insert(0, cfg["repo"])
from lpipsPyTorch.modules.lpips import LPIPS
if FAST:
    sys.path.pop(0)
    sys.path[:0] = [cfg["lib"], cfg["code"]]
import scene
import gaussian_renderer
assert scene.__file__.startswith(cfg["code"] if FAST else cfg["repo"])
from scene.gaussian_model import GaussianModel
from fused_ssim import fused_ssim
spec = importlib.util.spec_from_file_location("kerbl_loss_utils", cfg["repo"] + "/utils/loss_utils.py")
kerbl_loss = importlib.util.module_from_spec(spec); spec.loader.exec_module(kerbl_loss)
ssim = kerbl_loss.ssim
from utils.graphics_utils import focal2fov, getProjectionMatrix

DEV, W, H, ITERS, K = cfg["dev"], cfg["w"], cfg["h"], cfg["iters"], cfg["k"]
OUT, MODELS = Path(cfg["out"]), Path(cfg["models"])
FX = cfg["fx"]
TANX, TANY, NEAR, PI = W / (2 * FX), H / (2 * FX), 0.2, float(np.pi)
LAMBDA, MIN_SR, CYCLE, K_CYCLE, WARMUP = 0.05, 1e-3, ITERS // 5, 30, 200
OURS, SEED, TAU = arm == "ours", 100 * int(split[-1]), cfg["tau"]
T0 = time.time()
torch.manual_seed(0)

def say(msg):
    print(f"{tag:19s} {(time.time() - T0) / 60:5.1f} min | {msg}", flush=True)

# ---- cameras
def q2r(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)

def hermite(x, y, q):
    h = np.diff(x)
    d = np.diff(y, axis=0) / h[:, None]
    m = np.vstack([d[:1], np.zeros((len(x) - 2, y.shape[1])), d[-1:]])
    for i in range(1, len(x) - 1):
        m[i] = (h[i] * d[i-1] + h[i-1] * d[i]) / (h[i] + h[i-1])
    i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
    L = h[i][:, None]
    t = ((q - x[i]) / h[i])[:, None]
    return ((2*t**3 - 3*t**2 + 1) * y[i] + (t**3 - 2*t**2 + t) * L * m[i]
            + (-2*t**3 + 3*t**2) * y[i+1] + (t**3 - t**2) * L * m[i+1])

poses = pd.read_csv(cfg["poses"])
Q = poses[["qw", "qx", "qy", "qz"]].to_numpy(float)
R_ALL, T_ALL = q2r(Q), poses[["tx", "ty", "tz"]].to_numpy(float)
C_ALL = -np.einsum("nji,nj->ni", R_ALL, T_ALL)
is_train = (poses["split"] == "train").to_numpy()
VR, VC = [], []
for g in poses["group"].unique():
    sel = np.flatnonzero(is_train & (poses["group"] == g).to_numpy())
    if len(sel) == 0:
        continue
    sel = sel[np.argsort(poses["frame"].to_numpy()[sel])]
    x, q = poses["frame"].to_numpy(float)[sel], Q[sel].copy()
    for k in range(1, len(q)):
        if q[k] @ q[k-1] < 0:
            q[k] *= -1
    t = np.arange(x[0], x[-1] + 0.25, 0.5)
    VC.append(hermite(x, C_ALL[sel], t)); VR.append(q2r(hermite(x, q, t)))
n_path = sum(map(len, VC))
gpu = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
VR, VC = gpu(np.concatenate(VR)), gpu(np.concatenate(VC))
TR, TC = gpu(R_ALL[is_train]), gpu(C_ALL[is_train])

fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
PROJ = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
def camera(k):
    m = np.eye(4); m[:3, :3] = R_ALL[k]; m[:3, 3] = T_ALL[k]
    view = gpu(m).transpose(0, 1)
    return SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H,
                           world_view_transform=view, full_proj_transform=view @ PROJ,
                           camera_center=gpu(C_ALL[k]), image_name=poses["image"].iloc[k])
CAMS = [camera(k) for k in range(len(poses))]
GT = np.load(cfg["gt"], mmap_mode="r")
def gt(k):
    return torch.from_numpy(np.array(GT[k])).to(DEV).permute(2, 0, 1).float() / 255

# ---- model
model = GaussianModel(3)
model.load_ply(cfg["ply"][split])
def render(cam, model, pipe, bg):
    if not FAST:
        return gaussian_renderer.render(cam, model, pipe, bg)
    return gaussian_renderer.render_fastgs(cam, model, pipe, bg, 0.5)      # 0.5: official value of "mult", training and rendering
def scales():
    return model.get_scaling
def opacity():
    return model.get_opacity[:, 0]
ATTR = {"_xyz": None, "_features_dc": 0.0025, "_features_rest": 0.0025 / 20,
        "_opacity": 0.025, "_scaling": 0.005, "_rotation": 0.001}
centre = C_ALL[is_train].mean(0)
EXTENT = 1.1 * np.linalg.norm(C_ALL[is_train] - centre, axis=1).max()
ATTR["_xyz"] = 0.0000016 * EXTENT                          # Kerbl final rate

@torch.no_grad()
def solid_angles(Rs, Cs):
    """Sigma-ellipsoid solid angle, max over cameras that see the Gaussian (same formula as E8.02)."""
    X, S = model._xyz, scales()
    q = torch.nn.functional.normalize(model._rotation)
    w, u, vol, smax = q[:, :1], q[:, 1:], S.prod(1), S.max(1).values
    best = torch.zeros(len(X), device=DEV)
    for Rk, Ck in zip(Rs, Cs):
        d = X - Ck
        p = d @ Rk.T
        z = p[:, 2]
        seen = (z > NEAR) & (p[:, 0].abs() <= TANX * z + 3 * smax) & (p[:, 1].abs() <= TANY * z + 3 * smax)
        local = d + 2 * torch.cross(u, torch.cross(u, d, dim=1) - w * d, dim=1)               # R^T d
        area = vol * (local / S).norm(dim=1) / d.norm(dim=1).clamp_min(1e-6) ** 3
        best = torch.maximum(best, area * seen)
    return best

opt = torch.optim.Adam([{"params": [getattr(model, a)], "lr": lr, "base": lr, "name": a} for a, lr in ATTR.items()], lr=0.0, eps=1e-15)
ORIGINAL = torch.arange(len(model._xyz), device=DEV)       # index of each Gaussian in the 30K model
removed = []

def prune(ranking, k, step):
    """Delete the k highest-ranked Gaussians and keep the Adam state of the others."""
    global ORIGINAL
    with torch.no_grad():
        a_train = solid_angles(TR, TC)
        area = {"excess": lambda: (solid_angles(VR, VC) - a_train).clamp_min(0),
                "corridor": lambda: solid_angles(VR, VC), "train_views": lambda: a_train}[ranking]()
        score = area * opacity()
        ids = torch.topk(score, k).indices
        if OURS:
            ids = ids[score[ids] > TAU]                    # the gate
        keep = torch.ones(len(area), dtype=torch.bool, device=DEV); keep[ids] = False
    removed.append(pd.DataFrame({"step": step, "ranking": ranking, "id_30K": ORIGINAL[ids].cpu().numpy()}))
    ORIGINAL = ORIGINAL[keep]
    say(f"step {step}: {len(ids)} removed by {ranking}, limit {k}")
    for grp in opt.param_groups:
        old = grp["params"][0]
        new = torch.nn.Parameter(old.detach()[keep].clone())
        state = opt.state.pop(old, None)
        if state:
            opt.state[new] = {n: v[keep].clone() if torch.is_tensor(v) and v.shape == old.shape else v for n, v in state.items()}
        grp["params"] = [new]
        setattr(model, grp["name"], new)

# ---- evaluation
pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
BG = torch.zeros(3, device=DEV)
lpips = LPIPS("vgg", "0.1").to(DEV).eval()
role = poses["split"].to_numpy()
is_val = role == "val"
train_eval = np.flatnonzero(is_train)[::9]
eval_idx = np.concatenate([np.flatnonzero(is_val), train_eval])
rows = []
@torch.no_grad()
def evaluate(step, full):
    """Validation views and 1/9 of the training views; full adds SSIM and LPIPS on validation."""
    for k in eval_idx:
        img, ref = render(CAMS[k], model, pipe, BG)["render"].clamp(0, 1), gt(k)      # scored clamped, as in E11.07
        r = {"split": split, "arm": arm, "step": step, "image": poses["image"].iloc[k], "group": poses["group"].iloc[k],
             "frame": poses["frame"].iloc[k], "role": role[k], "PSNR": (-10 * torch.log10(torch.mean((img - ref) ** 2))).item()}
        if full and role[k] != "train":
            r["SSIM"], r["LPIPS"] = ssim(img, ref).item(), lpips(img[None], ref[None]).item()
        rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(OUT / f"{tag}_per_view.csv", index=False)
    m = d[d["step"] == step].groupby("role")["PSNR"].mean()
    say(f"step {step}: val {m['val']:.3f} dB, train {m['train']:.3f} dB")

say(f"{len(TC)} training cameras, {len(VC)} virtual cameras ({n_path} on flight paths)")
if arm == "ours":
    evaluate(-1, True)                                     # 30,000-iteration model
    base = pd.DataFrame(rows).query("role == 'val'")["PSNR"].mean()
    if abs(base - cfg["base_psnr"][split]) > 0.05:
        raise RuntimeError(f"Base model scores {base:.3f} dB here, {cfg['base_psnr'][split]} dB earlier")
    excess = solid_angles(VR, VC) - solid_angles(TR, TC)   # report only: does this scene show the effect at all?
    excess = {f"above_{t:g}_sr": int((excess * opacity() > t).sum()) for t in (0.001, 0.01, 0.1, 1.0)}
    say(f"Gaussians whose opacity x excess solid angle is {excess}; none removed yet")
# control deletes as many as ours did at the same step
COUNT = None if OURS else json.loads((OUT / f"{split}_ours_done.json").read_text())["removed_per_step"]
prune(*(("excess", K) if OURS else ("train_views", COUNT[0])), 0)
say(f"{len(model._xyz):,} Gaussians, {sum(map(len, removed))} removed")
evaluate(0, False)

# ---- fine-tune
view_rng, path_rng = np.random.default_rng(SEED), np.random.default_rng(SEED + 1)
train_ids, stack, t_train = np.flatnonzero(is_train), [], time.time()
for it in range(1, ITERS + 1):
    if not stack:
        stack = view_rng.permutation(train_ids).tolist()
    k = stack.pop()
    for grp in opt.param_groups:
        grp["lr"] = grp["base"] * min(1.0, it / WARMUP)
    img, ref = render(CAMS[k], model, pipe, BG)["render"], gt(k)
    loss = 0.8 * (img - ref).abs().mean() + 0.2 * (1 - fused_ssim(img[None], ref[None]))
    if OURS:
        if (it - 1) % CYCLE == 0:
            a_train = solid_angles(TR, TC).clamp_max(PI)
        v = int(path_rng.integers(len(VC)))
        w = solid_angles(VR[v:v+1], VC[v:v+1]).clamp_max(PI) - a_train
        ids = torch.nonzero(w > MIN_SR)[:, 0]
        loss = loss + LAMBDA * (opacity()[ids] * w[ids]).sum() / PI
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    if it % 250 == 0:
        if not torch.isfinite(loss):
            raise RuntimeError("Loss is not finite")
        eta = (time.time() - t_train) / it * (ITERS - it) / 60
        say(f"iter {it}/{ITERS}, loss {loss.item():.4f}, {eta:.0f} min left")
    if it % CYCLE == 0 and it < ITERS:                      # no deletion after the last iteration
        prune(*(("corridor", K_CYCLE) if OURS else ("train_views", COUNT[it // CYCLE])), it)
        evaluate(it, False)
train_min = (time.time() - t_train) / 60
evaluate(ITERS, True)
if removed:
    pd.concat(removed).to_csv(OUT / f"{tag}_removed.csv", index=False)

# ---- save
with torch.no_grad():
    for k in np.flatnonzero(is_val)[5::20]:
        img = (render(CAMS[k], model, pipe, BG)["render"].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(img).save(OUT / f"{tag}_{poses['group'].iloc[k]}_{poses['frame'].iloc[k]}.jpg", quality=92)
    if OURS:                                               # control models are not saved
        cols = [model._xyz, torch.zeros_like(model._xyz), model._features_dc.transpose(1, 2).flatten(1),
                model._features_rest.transpose(1, 2).flatten(1), model._opacity, model._scaling, model._rotation]
        table = np.ascontiguousarray(torch.cat([c.detach().cpu() for c in cols], 1).numpy().astype("<f4"))
        names = [(n, "<f4") for n in model.construct_list_of_attributes()]
        assert len(names) == table.shape[1]
        ply = MODELS / split / arm / f"iteration_{30000 + ITERS}" / "point_cloud.ply"
        ply.parent.mkdir(parents=True, exist_ok=True)
        PlyData([PlyElement.describe(table.view(names).reshape(-1), "vertex")]).write(str(ply))
    alpha = opacity()
    info = {"split": split, "arm": arm, "gaussians": len(alpha), "alpha_below_0.005": int((alpha < 0.005).sum()),
            "train_minutes": train_min, "peak_GB": torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0,
            "lambda": LAMBDA, "min_sr": MIN_SR, "virtual_cameras": len(VC), "excess": excess if arm == "ours" else None, "tau": TAU, "removed_per_step": [len(r) for r in removed], "removed": int(sum(len(r) for r in removed))}
(OUT / f"{tag}_done.json").write_text(json.dumps(info, indent=2))
say("ARM DONE")
'''
script = {}
for n, text in (("trainer", TRAINER), ("renderer", RENDERER), ("scorer", SCORER), ("recipe", RECIPE)):
    script[n] = DATA / f"e11_09_{n}.py"
    script[n].write_text(text, encoding="utf-8"); shutil.copy(script[n], OUT)

# ---------------------------------------------------------------- 4. run: smoke test, then 30,000 iterations; one method per GPU
RUNNING, STOP = set(), threading.Event()
def ply_of(m):
    return MODELS / m / f"point_cloud/iteration_{ITERS}/point_cloud.ply"

def run(tag, cmd, gpu, cwd, total=None, follow=False):
    """Run one process with a log file; print progress when total is given, or the step lines when follow is set."""
    if STOP.is_set():
        raise RuntimeError("stopped")
    log = OUT / f"{tag}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2",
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
        if follow:
            lines = log.read_text(errors="replace").splitlines(keepends=True)
            lines = [l.rstrip() for l in lines if l.endswith("\n")]
            for line in lines[shown:]:
                if "| step" in line or "excess" in line or re.search(r"iter \d+000/", line):
                    print(f"  gpu{gpu} {line}", flush=True)
            shown = len(lines)
    RUNNING.discard(proc)
    if proc.returncode:
        tail = "\n".join(log.read_text(errors="replace").replace("\r", "\n").splitlines()[-25:])
        raise RuntimeError(f"{tag} failed (exit {proc.returncode}). Last log lines:\n{tail}")
    return (time.time() - start) / 60

def pipeline(m, gpu):
    variant, seed = m.rsplit("_s", 1)
    def train(tag, scene, model_dir, iters, *more):
        shutil.rmtree(model_dir, ignore_errors=True)                   # leftovers of an interrupted run
        return run(tag, [script["trainer"], CODE, LIB, SCENE / f"{tag}_report.json", seed, "-s", SCENE / scene, "-m", model_dir,
                         "--iterations", iters, "--resolution", W, "--data_device", "cpu", "--sh_degree", 3, "--lambda_dssim", 0.2,
                         "--save_iterations", iters, "--test_iterations", -1, *VARIANTS[variant], *more], gpu, CODE, iters)
    def score(tag, ply, n_max, folder=OUT):
        run(f"{tag}_render", [script["renderer"], CODE, LIB, METHOD, ply, POSES, SCENE / tag, n_max, W, H], gpu, CODE)
        run(f"{tag}_score", [script["scorer"], REPO, tag, SCENE / tag, POSES, gt_file, folder / tag, DEV], gpu, REPO)
        (SCENE / f"{tag}.npy").unlink()
        info = json.loads((SCENE / f"{tag}.json").read_text()); info.pop("rows")
        return info
    if (OUT / f"{m}_done.json").is_file() and ply_of(m).is_file():
        say(f"{m}: training already finished"); recipe(m, gpu); return
    if not (OUT / f"{m}_trained.json").is_file() or not ply_of(m).is_file():
        n, folder = SMOKE["iterations"], SCENE / f"{m}_smoke_model"
        t = train(f"{m}_smoke", "scene", folder, n, "--densify_until_iter", SMOKE["densify_until_iter"])
        score(f"{m}_smoke", folder / f"point_cloud/iteration_{n}/point_cloud.ply", 9999, SCENE)
        # Ten iterations of the recipe on the smoke model: a renderer mismatch or an error shows up now, not after the training.
        tune(m, "ours", gpu, folder / f"point_cloud/iteration_{n}/point_cloud.ply", val_psnr(SCENE / f"{m}_smoke_per_view.csv"),
             SCENE / f"{m}_smoke_recipe", SCENE / f"{m}_smoke_recipe", 10, f"{m}_smoke_recipe", False)
        shutil.rmtree(SCENE / f"{m}_smoke_recipe")
        shutil.rmtree(folder)
        say(f"gpu{gpu} {m}: smoke test passed ({t:.1f} min); training on {len(train_rows)} images starts")
        minutes = train(m, "scene", MODELS / m, ITERS)
        report = json.loads((SCENE / f"{m}_report.json").read_text())
        (OUT / f"{m}_trained.json").write_text(json.dumps({"train_minutes": minutes, **report, "sha256": sha(ply_of(m)),
                                                           "ply_MB": ply_of(m).stat().st_size / 2**20}))
    say(f"gpu{gpu} {m}: training done, scoring")
    info = {"method": SOURCE[0], "variant": variant, "seed": int(seed), "commit": SOURCE[2], "options": [str(o) for o in VARIANTS[variant]],
            **score(m, ply_of(m), 9999), **json.loads((OUT / f"{m}_trained.json").read_text())}
    for p in (MODELS / m).rglob("*.ply"):                              # keep only the trained model
        if p != ply_of(m) and "ours" not in p.parts:
            p.unlink()
    (OUT / f"{m}_done.json").write_text(json.dumps(info, indent=2))
    say(f"gpu{gpu} {m}: base done")
    recipe(m, gpu)

def tune(m, arm, gpu, ply, base, out, models, iters, tag, follow):
    """One arm of the recipe (E9.06) in its own process."""
    out.mkdir(parents=True, exist_ok=True)
    cfg = SCENE / f"{tag}_cfg.json"
    cfg.write_text(json.dumps({"method": METHOD, "repo": str(REPO), "code": str(CODE), "lib": str(LIB), "ply": {m: str(ply)}, "base_psnr": {m: base},
                               "tau": TAU, "poses": str(POSES), "fx": FX, "gt": str(gt_file), "out": str(out), "models": str(models), "dev": DEV,
                               "w": W, "h": H, "iters": iters, "k": K}))
    run(tag, [script["recipe"], cfg, m, arm], gpu, REPO, follow=follow)

def val_psnr(csv):
    return pd.read_csv(csv).query("split == 'val'")["PSNR"].mean()

def recipe(m, gpu):
    """Frozen recipe, then its control, on the model that was just trained."""
    base = val_psnr(OUT / f"{m}_per_view.csv")
    for arm in ARMS:                                                    # control needs the counts of ours
        if (OUT / f"{m}_{arm}_done.json").is_file():
            continue
        say(f"gpu{gpu} {m}: {arm} started (base {base:.3f} dB)")
        tune(m, arm, gpu, ply_of(m), base, OUT, MODELS, FT_ITERS, f"{m}_{arm}", True)
    say(f"gpu{gpu} {m}: DONE")

# Download the LPIPS weights once, before the trainings need them.
subprocess.run([sys.executable, "-c", "from lpipsPyTorch.modules.lpips import LPIPS; LPIPS('vgg', '0.1')"], cwd=REPO, check=True)
gpus = Queue()
n_gpu = max(1, torch.cuda.device_count())
for g in range(n_gpu):
    gpus.put(g)
if n_gpu < 2:
    print("WARNING: one GPU only; expect about twice the time.")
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
if failed:
    raise RuntimeError(f"Failed: {sorted(failed)}. Send this output and run the cell again; finished parts are kept.")
trained = {m: json.loads((OUT / f"{m}_done.json").read_text()) for m in METHODS}
d = pd.concat([pd.read_csv(OUT / f"{s}_{a}_per_view.csv") for s in METHODS for a in ARMS])
info = [json.loads((OUT / f"{s}_{a}_done.json").read_text()) for s in METHODS for a in ARMS]
def views(s, arm, role="val"):
    arm, step = ("ours", -1) if arm == "base" else (arm, FT_ITERS)
    return d[(d["split"] == s) & (d["arm"] == arm) & (d["step"] == step) & (d["role"] == role)].set_index("image").sort_values(["group", "frame"])
rows = []
for s in METHODS:
    for a in ["base", *ARMS]:
        v, t = views(s, a), views(s, a, "train")
        if len(v) != 75:
            raise RuntimeError(f"{s} {a}: {len(v)} validation views")
        rows.append({"model": s, "arm": a, "val_PSNR": v["PSNR"].mean(), "SSIM": v["SSIM"].mean(), "LPIPS": v["LPIPS"].mean(), "min_PSNR": v["PSNR"].min(),
                     "below_18dB": int((v["PSNR"] < 18).sum()), "train_PSNR": t["PSNR"].mean(), **v.groupby("group")["PSNR"].mean().reindex(GROUPS).to_dict()})
table = pd.DataFrame(rows)

def contrast(v, a, b, skip=()):
    """Mean difference over views and seeds; 95% interval over blocks of up to 10 neighbouring validation images of one altitude."""
    one = [views(s, a)[["PSNR", "SSIM", "LPIPS"]] - views(s, b)[["PSNR", "SSIM", "LPIPS"]] for s in METHODS]
    x = views(METHODS[0], a)
    e = sum(o.loc[x.index] for o in one) / len(one)
    block = x["group"] + "_" + (x.groupby("group").cumcount() // 10).astype(str)
    keep = ~x["group"].isin(skip)
    e, block = e[keep], block[keep]
    g = e["PSNR"].groupby(block).agg(["sum", "size"]).to_numpy(float)
    pick = g[np.random.default_rng(0).integers(0, len(g), (5000, len(g)))].sum(1)
    boot = pick[:, 0] / pick[:, 1]
    return {"variant": v, "contrast": f"{a} - {b}", "views": "all" if not skip else "without " + "/".join(skip), "PSNR": e["PSNR"].mean(),
            "block_lo": np.percentile(boot, 2.5), "block_hi": np.percentile(boot, 97.5), "SSIM": e["SSIM"].mean(), "LPIPS": e["LPIPS"].mean(),
            **{f"seed{i}": o["PSNR"].mean() for i, o in enumerate(one)}, "worse_0.1": int((e["PSNR"] < -0.1).sum()), "n": len(e), "blocks": len(g)}
contrasts = pd.DataFrame([contrast(v, a, b, skip) for v in (METHOD,) for a, b in (("ours", "control"), ("ours", "base"), ("control", "base"))
                          for skip in ((), ("200m", "257m"))])
def passes(v, name):
    c = contrasts[(contrasts["variant"] == v) & (contrasts["contrast"] == name) & (contrasts["views"] == "all")].iloc[0]
    return bool(c["PSNR"] > 0 and c["block_lo"] > 0)
verdict = {v: {"1 recipe improves X at this density": passes(v, "ours - control"),
               "2 ours above X at this density": passes(v, "ours - control") and passes(v, "ours - base")} for v in (METHOD,)}

table.to_csv(OUT / "E11_09_table.csv", index=False)
contrasts.to_csv(OUT / "E11_09_contrasts.csv", index=False)
(OUT / "E11_09_summary.json").write_text(json.dumps({"experiment": "E11.09 sparse flight", "method": METHOD, "keep_every": KEEP, "training_images": len(train_rows), "initial_points": N_INIT, "trained": trained, "tau": TAU, "verdict": verdict,
    "rule": "1: ours - control > 0 with block interval above 0; 2: rule 1 and ours - base > 0 with block interval above 0; mean of two seeds; 3: a general statement needs rules 1 and 2 for both methods at the same KEEP", "arms": info, "test_images_opened": 0}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E11_09_{METHOD}_keep{KEEP}_results"), "zip", OUT))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(f"\n4px_zeit validation, 75 views | {SOURCE[0]}, {len(train_rows)} training images, {N_INIT:,} initial points\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
print("\nPSNR by altitude\n" + table[["model", "arm", *GROUPS]].round(2).to_string(index=False))
print("\n" + contrasts.round(3).to_string(index=False))
print("\n" + pd.DataFrame(info)[["split", "arm", "gaussians", "removed_per_step", "virtual_cameras", "train_minutes", "peak_GB"]].round(1).to_string(index=False))
print("\nExcess solid angle in the base models:", {i["split"]: i["excess"] for i in info if i["excess"]})
print("RULE:", verdict)
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
say(f"E11.09 {METHOD} keep {KEEP} CELL DONE")
