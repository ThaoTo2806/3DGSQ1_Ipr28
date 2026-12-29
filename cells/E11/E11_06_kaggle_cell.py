# Cell E11.06 — RECIPE WITH THE FROZEN GATE ON THE MIP-SPLATTING AND PIXEL-GS MODELS OF THE ALTITUDE SPLITS (replaces E11.05)
# ONE SPLIT PER ACCOUNT: change only the SPLIT line below ("A", "B", "C" or "D"). GPU T4 x2 strongly preferred.
# Attach the matching dataset 4px_zeit_E11_03_split?_models as input, then run R0.01, R0.02b, R0.03b, R0.03 and this cell.
# Validation and unseen training altitudes only, test images never opened. Safe to rerun: finished arms are skipped.
#
#   base           the 30,000-iteration model of E11.03 (scored again here as a check)
#   ours           recipe of E9.03 plus the gate of E9.05 (0.03 sr); virtual cameras on the flown altitudes only
#   control        deletes exactly as many Gaussians as ours at every step, ranking from training cameras only, no loss
#   ours_between   exploratory (E10.03): virtual cameras also between flight levels; second hypothesis below
import hashlib, io, json, os, re, shutil, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

SPLIT = "A"                        # <<<<<< CHANGE THIS: "A", "B", "C" or "D"

T0 = time.time()
WORK, INPUT, TMP, DATA = Path("/kaggle/working"), Path("/kaggle/input"), Path("/tmp/e9_01"), Path("/tmp/e11_06")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E11/E11_06_split{SPLIT}"
MODELS = WORK / f"4px_zeit_E11_06_split{SPLIT}_models"
for p in (OUT, MODELS, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, FT_ITERS, K = "cuda", 1600, 900, 5000, 1000
FX = 0.853690 * W
METHODS, ARMS = ["mip", "pix"], ["ours", "control", "ours_between"]; TAU = 0.03   # "ours" also scores the base model at step -1
SOURCE = {"mip": ("Mip-Splatting", "https://github.com/autonomousvision/mip-splatting.git", "dda02ab5ecf45d6edb8c540d9bb65c7e451345a9", "kernel_size"),
          "pix": ("Pixel-GS", "https://github.com/zhengzhang01/Pixel-GS.git", "05c9d557aa3749bb1ff05e2627943afdd9c18ffd", "depth_threshold")}
# SHA256 and size of each base model, its PSNR on unseen altitudes and on validation views of seen altitudes (E11.03)
BASES = {"A": {"mip": ("ee912f4f18c6afa0daa7faea3117cf60c21281467f6262efe96109391387fff1", 657953145, 13.713, 21.957),
               "pix": ("6004f6008b8f40d4897ad392148ec4dd2bb8594473bd29d88579964d50ea86b5", 1207554204, 13.848, 21.305)},
         "B": {"mip": ("356ea35ec2028782f015ee51bbbb2494783a376d06102d7ba8fb235d44ad24b5", 787527513, 21.419, 21.705),
               "pix": ("bb82775618cf9d96fefeeb58f48a8a4072b78525e915eb569017340180a273a8", 1374045284, 20.955, 20.716)},
         "C": {"mip": ("92bcb2b16d89ffa83413ec6b1e94f9cd6e42d7befa46e90d5593cb16401274ca", 835136613, 20.89, 23.402),
               "pix": ("73aa8e338c9873618d167d25eb09893d1bc82097d8ddcbb2237e103433490ab4", 1315690388, 21.886, 21.295)},
         "D": {"mip": ("a4c48665c7af9f80b9ec04b214180fbe228a7b2dc6be4b63440a70ba1c36f680", 1076716917, 20.987, 22.115),
               "pix": ("d830ad3ed7bac52890447260959e71ed4c2d5309d00ffc657ebf9eca369c421c", 1450839228, 20.694, 21.544)}}
UNSEEN, N_TRAIN = {"A": (["160m", "257m"], 358), "B": (["350m", "450m"], 428), "C": (["110m", "200m"], 351), "D": (["55m"], 420)}[SPLIT]
if SPLIT not in BASES:
    raise RuntimeError(f"Split {SPLIT}: the E11.03 models are not registered in this cell yet.")
GROUPS = ["55m", "110m", "160m", "200m", "257m", "350m", "450m"]
# Rule fixed before the run, per base model, ours only:
#   seen altitudes (validation views): ours - control > 0; the interval is decided on all splits pooled, after every account has finished
#   unseen altitudes: ours - base >= -0.1 dB (no harm)
# Second hypothesis, found on Kerbl models (E10.02, E10.03) and fixed here before any Mip-Splatting / Pixel-GS result:
#   splits A and C, where every unseen altitude lies BETWEEN flown altitudes: ours_between - control > 0 on unseen views
#   splits B and D (unseen altitude above or below all flights): no gain is claimed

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
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, fused_ssim"], check=True)
if shutil.disk_usage(WORK).free < 8 * 2**30:
    raise RuntimeError(f"Need 8 GB free in {WORK}.")

BASE, files = {}, [p for root in (INPUT, *WORK.glob("4px_zeit_E11_03_split*_models")) for p in root.rglob("*.ply")]
for m in METHODS:
    digest, size = BASES[SPLIT][m][:2]
    BASE[m] = next((p for p in files if p.stat().st_size == size and sha(p) == digest), None)
    if BASE[m] is None:
        raise RuntimeError(f"Split {SPLIT}: {SOURCE[m][0]} model of E11.03 not found. Add the dataset 4px_zeit_E11_03_split{SPLIT}_models as input.")
    print(f"{SOURCE[m][0]}: {BASE[m]}, SHA256 verified")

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
poses["role"] = np.where(poses["group"].isin(UNSEEN), "unseen", np.where(poses["split"] == "train", "train", "seen_val"))
if (poses["role"] == "train").sum() != N_TRAIN:
    raise RuntimeError(f"Split {SPLIT}: expected {N_TRAIN} training images")
poses.to_csv(DATA / "poses.csv", index=False)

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
say(f"{len(poses)} train/val images ready; split {SPLIT}: unseen {UNSEEN}, {N_TRAIN} training images")

# ---------------------------------------------------------------- 2. official code, one private rasterizer per method
def prepare(m):
    """Clone the pinned commit and build its rasterizer into its own folder; the installed Kerbl rasterizer is not touched."""
    title, url, commit, field = SOURCE[m]
    code, lib = DATA / f"{m}_code", DATA / f"{m}_lib"
    if not (DATA / f"{m}_built").is_file():
        shutil.rmtree(code, ignore_errors=True); shutil.rmtree(lib, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", url, str(code)], check=True)
        subprocess.run(["git", "-C", str(code), "checkout", "-q", commit], check=True)
        src = code / "submodules/diff-gaussian-rasterization"
        header = src / "cuda_rasterizer/rasterizer_impl.h"
        text = header.read_text()
        if "<cstdint>" not in text:                                   # same compiler fix as R0.03b
            header.write_text(text.replace("#include <vector>", "#include <vector>\n#include <cstdint>", 1))
        from torch.utils.cpp_extension import CUDA_HOME
        gpu = torch.cuda.get_device_properties(0)
        env = dict(os.environ, CUDA_HOME=str(CUDA_HOME), MAX_JOBS="2", TORCH_CUDA_ARCH_LIST=f"{gpu.major}.{gpu.minor}")
        with open(OUT / f"{m}_build.log", "w") as log:
            code_ = subprocess.run([sys.executable, "-m", "pip", "install", "-v", "--no-build-isolation", "--no-deps", "--no-cache-dir",
                                    "--target", str(lib), str(src)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if code_:
            lines = (OUT / f"{m}_build.log").read_text(errors="replace").splitlines()
            raise RuntimeError(f"{title}: build failed\n" + "\n".join([l for l in lines if "error" in l.lower()][:12] or lines[-30:]))
    probe = (f"import sys; sys.path.insert(0, {str(lib)!r}); import torch, diff_gaussian_rasterization as d; "
             f"assert d.__file__.startswith({str(lib)!r}), d.__file__; assert {field!r} in d.GaussianRasterizationSettings._fields")
    subprocess.run([sys.executable, "-c", probe], check=True)
    head = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise RuntimeError(f"{title}: unexpected commit {head}")
    (DATA / f"{m}_built").write_text("ok")
    say(f"{title}: commit {commit[:7]}, rasterizer built")
with ThreadPoolExecutor(2) as pool:
    list(pool.map(prepare, METHODS))

# ---------------------------------------------------------------- 3. worker
WORKER = r'''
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
MIP = split == "mip"
# Metrics come from the Kerbl repo (as in every other experiment), model and renderer from the method's own repo.
sys.path.insert(0, cfg["repo"])
from lpipsPyTorch.modules.lpips import LPIPS
sys.path.pop(0)
sys.path[:0] = [cfg["lib"][split], cfg["code"][split]]
import scene
import diff_gaussian_rasterization
assert diff_gaussian_rasterization.__file__.startswith(cfg["lib"][split]) and scene.__file__.startswith(cfg["code"][split])
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render as official_render
from fused_ssim import fused_ssim
# Loaded last: this file imports diff_gaussian_rasterization, which must already be the method's own build.
spec = importlib.util.spec_from_file_location("kerbl_loss_utils", cfg["repo"] + "/utils/loss_utils.py")
kerbl_loss = importlib.util.module_from_spec(spec); spec.loader.exec_module(kerbl_loss)
ssim = kerbl_loss.ssim
from utils.graphics_utils import focal2fov, getProjectionMatrix

DEV, W, H, ITERS, K = cfg["dev"], cfg["w"], cfg["h"], cfg["iters"], cfg["k"]
OUT, MODELS = Path(cfg["out"]), Path(cfg["models"])
FX = cfg["fx"]
TANX, TANY, NEAR, PI = W / (2 * FX), H / (2 * FX), 0.2, float(np.pi)
LAMBDA, MIN_SR, CYCLE, K_CYCLE, WARMUP = 0.05, 1e-3, ITERS // 5, 30, 200
OURS, SEED, TAU = arm.startswith("ours"), 0, cfg["tau"]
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
role = poses["role"].to_numpy()
is_train = role == "train"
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
if arm == "ours_between":
    # Every training view is joined to the view of the next seen altitude with the closest heading;
    # virtual cameras sit at 1/4, 1/2 and 3/4 of the way.
    level = {g: np.flatnonzero(is_train & (poses["group"] == g).to_numpy()) for g in poses["group"][is_train].unique()}
    X = np.concatenate([C_ALL[i] - C_ALL[i].mean(0) for i in level.values()])
    up = np.linalg.svd(X, full_matrices=False)[2][2]                 # normal of the horizontal flight levels
    head = R_ALL[:, 2] - np.outer(R_ALL[:, 2] @ up, up)
    head /= np.linalg.norm(head, axis=1, keepdims=True)
    order = sorted(level, key=lambda g: int(g[:-1]))
    for lo, hi in zip(order[:-1], order[1:]):
        cos = head[level[lo]] @ head[level[hi]].T
        near = cos.argmax(1)
        ok = cos.max(1) > np.cos(np.radians(15))
        a, b = level[lo][ok], level[hi][near[ok]]
        qa = Q[a] / np.linalg.norm(Q[a], axis=1, keepdims=True)
        qb = Q[b] / np.linalg.norm(Q[b], axis=1, keepdims=True)
        qb = qb * np.where((qa * qb).sum(1, keepdims=True) < 0, -1, 1)
        for f in (0.25, 0.5, 0.75):
            VC.append((1 - f) * C_ALL[a] + f * C_ALL[b]); VR.append(q2r((1 - f) * qa + f * qb))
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
    return official_render(cam, model, pipe, bg, **EXTRA)
def scales():
    return model.get_scaling_with_3D_filter if MIP else model.get_scaling
def opacity():
    """Rendered opacity. The gradient reaches the opacity parameter only, as in the recipe on Kerbl models."""
    a = model.get_opacity[:, 0]
    if MIP:
        s = model.get_scaling.detach()
        a = a * (s / torch.sqrt(s ** 2 + model.filter_3D ** 2)).prod(1)
    return a
ATTR = {"_xyz": None, "_features_dc": 0.0025, "_features_rest": 0.0025 / 20,
        "_opacity": 0.025, "_scaling": 0.005, "_rotation": 0.001}
centre = C_ALL[is_train].mean(0)
EXTENT = 1.1 * np.linalg.norm(C_ALL[is_train] - centre, axis=1).max()
ATTR["_xyz"] = 0.0000016 * EXTENT                          # Kerbl final rate
# Official training values. The Pixel-GS threshold only scales the screen-space gradient used for densification, which is off here.
EXTRA = {"kernel_size": 0.1} if MIP else {"depth_threshold": 0.37 * float(EXTENT)}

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
    if MIP:
        model.filter_3D = model.filter_3D[keep]

# ---- evaluation
pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
BG = torch.zeros(3, device=DEV)
lpips = LPIPS("vgg", "0.1").to(DEV).eval()
is_val = (poses["split"] == "val").to_numpy()
train_eval = np.flatnonzero(is_train)[::9]
full_idx, quick_idx = np.concatenate([np.flatnonzero(~is_train), train_eval]), np.concatenate([np.flatnonzero(is_val), train_eval])
rows = []
@torch.no_grad()
def evaluate(step, full):
    """full: every unseen-altitude view + seen validation + 1/9 of the training views; quick: validation views and training views."""
    for k in full_idx if full else quick_idx:
        img, ref = render(CAMS[k], model, pipe, BG)["render"], gt(k)
        r = {"split": split, "arm": arm, "step": step, "image": poses["image"].iloc[k], "group": poses["group"].iloc[k],
             "frame": poses["frame"].iloc[k], "role": role[k], "PSNR": (-10 * torch.log10(torch.mean((img - ref) ** 2))).item()}
        if full and role[k] != "train":
            r["SSIM"], r["LPIPS"] = ssim(img, ref).item(), lpips(img[None], ref[None]).item()
        rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(OUT / f"{tag}_per_view.csv", index=False)
    m = d[d["step"] == step].groupby("role")["PSNR"].mean()
    say(f"step {step}: unseen {m['unseen']:.3f} dB{'' if full else ' (val part)'}, seen val {m['seen_val']:.3f} dB, train {m['train']:.3f} dB")

say(f"{len(TC)} training cameras, {len(VC)} virtual cameras ({n_path} on flight paths)")
if arm == "ours":
    evaluate(-1, True)                                     # base model of E11.03
    base = pd.DataFrame(rows).groupby("role")["PSNR"].mean()
    for r, expected in zip(("unseen", "seen_val"), cfg["base_psnr"][split]):
        if abs(base[r] - expected) > 0.05:
            raise RuntimeError(f"Base model scores {base[r]:.3f} dB on {r} views here, {expected} dB in E11.03")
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
    for g in dict.fromkeys(["200m", "257m", *poses["group"][role == "unseen"]]):
        k = np.flatnonzero(is_val & (poses["group"] == g).to_numpy())[0]
        img = (render(CAMS[k], model, pipe, BG)["render"].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(img).save(OUT / f"{tag}_{poses['group'].iloc[k]}_{poses['frame'].iloc[k]}.jpg", quality=92)
    cols = [model._xyz, torch.zeros_like(model._xyz), model._features_dc.transpose(1, 2).flatten(1),
            model._features_rest.transpose(1, 2).flatten(1), model._opacity, model._scaling, model._rotation, *([model.filter_3D] if MIP else [])]
    table = np.ascontiguousarray(torch.cat([c.detach().cpu() for c in cols], 1).numpy().astype("<f4"))
    names = [(n, "<f4") for n in model.construct_list_of_attributes()]
    assert len(names) == table.shape[1]
    ply = MODELS / split / arm / f"iteration_{30000 + ITERS}" / "point_cloud.ply"
    ply.parent.mkdir(parents=True, exist_ok=True)
    if OURS:                                                # control models are not needed again
        PlyData([PlyElement.describe(table.view(names).reshape(-1), "vertex")]).write(str(ply))
    alpha = opacity()
    info = {"split": split, "arm": arm, "gaussians": len(alpha), "alpha_below_0.005": int((alpha < 0.005).sum()),
            "train_minutes": train_min, "peak_GB": torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0,
            "lambda": LAMBDA, "min_sr": MIN_SR, "virtual_cameras": len(VC), "excess": excess if arm == "ours" else None, "tau": TAU, "removed_per_step": [len(r) for r in removed], "removed": int(sum(len(r) for r in removed))}
(OUT / f"{tag}_done.json").write_text(json.dumps(info, indent=2))
say("ARM DONE")
'''
worker, cfg_file = DATA / "e11_06_worker.py", DATA / "e11_06_cfg.json"
worker.write_text(WORKER, encoding="utf-8"); shutil.copy(worker, OUT)
subprocess.run([sys.executable, "-c", "from lpipsPyTorch.modules.lpips import LPIPS; LPIPS('vgg', '0.1')"], cwd=REPO, check=True)
cfg_file.write_text(json.dumps({"repo": str(REPO), "ply": {m: str(BASE[m]) for m in METHODS}, "base_psnr": {m: BASES[SPLIT][m][2:] for m in METHODS},
                                "code": {m: str(DATA / f"{m}_code") for m in METHODS}, "lib": {m: str(DATA / f"{m}_lib") for m in METHODS}, "tau": TAU, "poses": str(DATA / "poses.csv"), "fx": FX,
                                "gt": str(gt_file), "out": str(OUT), "models": str(MODELS), "dev": DEV, "w": W, "h": H,
                                "iters": FT_ITERS, "k": K}))

# ---------------------------------------------------------------- 4. run, one arm per GPU
gpus = list(range(max(1, torch.cuda.device_count())))
todo = [(m, arm) for arm in ARMS for m in METHODS if not (OUT / f"{m}_{arm}_done.json").is_file()]
say(f"{len(gpus)} GPU(s); jobs: {todo}")
if len(gpus) == 1:
    print("WARNING: one GPU only; expect about twice the time.")
running, failed, shown = {}, [], {}
try:
    while running or any(t[1] != "control" or (OUT / f"{t[0]}_ours_done.json").is_file() for t in todo):
        for g in gpus:
            ready = [t for t in todo if t[1] != "control" or (OUT / f"{t[0]}_ours_done.json").is_file()]
            if g not in running and ready:                      # control waits for the counts of ours
                s, job = ready[0]; todo.remove(ready[0])
                log = open(OUT / f"{s}_{job}.log", "w")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                running[g] = (s, job, time.time(), log, subprocess.Popen([sys.executable, str(worker), str(cfg_file), s, job], cwd=REPO, stdout=log,
                                                                       stderr=subprocess.STDOUT, env=env))
                say(f"gpu{g} {s}: {job} started")
        time.sleep(5)
        for g, (s, job, start, log, proc) in list(running.items()):
            code = proc.poll()
            text = (OUT / f"{s}_{job}.log").read_text(errors="replace")
            lines = text.splitlines()
            for line in lines[shown.get((s, job), 0):]:
                if "| step" in line or "removed" in line or "virtual" in line or "excess" in line or "DONE" in line or re.search(r"iter \d+[05]00/", line):
                    print(f"  gpu{g} {line}", flush=True)
            shown[s, job] = len(lines)
            if code is None:
                continue
            log.close(); del running[g]
            if code != 0:
                failed.append(f"{s} {job}")
                tail = "\n".join(text.replace("\r", "\n").splitlines()[-25:])
                print(f"\n{s} {job} FAILED (exit {code}). Last log lines:\n{tail}", flush=True)
                continue
finally:
    for s, job, start, log, proc in running.values():
        proc.kill()
if failed:
    raise RuntimeError(f"Failed: {failed}, not started: {todo}. Send this output; finished jobs are kept.")

# ---------------------------------------------------------------- 5. table
d = pd.concat([pd.read_csv(OUT / f"{m}_{a}_per_view.csv") for m in METHODS for a in ARMS]).rename(columns={"split": "model"})
info = [json.loads((OUT / f"{m}_{a}_done.json").read_text()) for m in METHODS for a in ARMS]
N_VIEWS = poses["role"].value_counts()
def views(m, arm, role):
    arm, step = ("ours", -1) if arm == "base" else (arm, FT_ITERS)
    v = d[(d["model"] == m) & (d["arm"] == arm) & (d["step"] == step) & (d["role"] == role)].set_index("image").sort_values(["group", "frame"])
    if role != "train" and len(v) != N_VIEWS[role]:
        raise RuntimeError(f"{m} {arm}: {len(v)} {role} views")
    return v
rows = []
for m in METHODS:
    for a in ["base", *ARMS]:
        u, v, t = (views(m, a, r) for r in ("unseen", "seen_val", "train"))
        rows.append({"model": m, "arm": a, "unseen_PSNR": u["PSNR"].mean(), "u_SSIM": u["SSIM"].mean(), "u_LPIPS": u["LPIPS"].mean(), "u_below_18dB": int((u["PSNR"] < 18).sum()),
                     "seen_val_PSNR": v["PSNR"].mean(), "s_SSIM": v["SSIM"].mean(), "s_LPIPS": v["LPIPS"].mean(), "s_below_18dB": int((v["PSNR"] < 18).sum()),
                     "train_PSNR": t["PSNR"].mean(), **pd.concat([u, v]).groupby("group")["PSNR"].mean().reindex(GROUPS).to_dict()})
table = pd.DataFrame(rows)

rng = np.random.default_rng(0)
def contrast(m, a, b, role):
    """Mean PSNR difference; 95% interval over blocks of up to 10 neighbouring images of one altitude."""
    x, y = views(m, a, role), views(m, b, role)
    e = x["PSNR"] - y["PSNR"]
    block = x["group"] + "_" + (x.groupby("group").cumcount() // 10).astype(str)
    g = e.groupby(block).agg(["sum", "size"]).to_numpy(float)
    pick = g[rng.integers(0, len(g), (5000, len(g)))].sum(1)
    boot = pick[:, 0] / pick[:, 1]
    return {"model": m, "views": role, "contrast": f"{a} - {b}", "PSNR": e.mean(), "block_lo": np.percentile(boot, 2.5), "block_hi": np.percentile(boot, 97.5),
            "SSIM": (x["SSIM"] - y["SSIM"]).mean(), "LPIPS": (x["LPIPS"] - y["LPIPS"]).mean(), "worse_0.1": int((e < -0.1).sum()), "n": len(e), "blocks": len(g)}
pairs = [("ours", "base"), ("ours", "control"), ("control", "base"), ("ours_between", "base"), ("ours_between", "control"), ("ours_between", "ours")]
contrasts = pd.DataFrame([contrast(m, a, b, r) for m in METHODS for r in ("seen_val", "unseen") for a, b in pairs])
C = contrasts.set_index(["model", "views", "contrast"])["PSNR"]
checks = {m: {"seen: ours - control > 0": bool(C[m, "seen_val", "ours - control"] > 0),
              "unseen: ours - base >= -0.1 dB": bool(C[m, "unseen", "ours - base"] >= -0.1),
              **({"unseen between flights: ours_between - control > 0": bool(C[m, "unseen", "ours_between - control"] > 0)} if SPLIT in "AC" else {})} for m in METHODS}

table.to_csv(OUT / "E11_06_table.csv", index=False)
contrasts.to_csv(OUT / "E11_06_contrasts.csv", index=False)
(OUT / "E11_06_summary.json").write_text(json.dumps({"experiment": f"E11.06 gated recipe on E11.03 models, split {SPLIT}", "unseen": UNSEEN, "checks": checks,
    "note": "interval for the seen-altitude rule is computed on all splits pooled; ours_between is tested on splits A and C only", "arms": info,
    "base_sha256": {m: BASES[SPLIT][m][0] for m in METHODS}, "test_images_opened": 0}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E11_06_split{SPLIT}_results"), "zip", OUT))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(f"\nSplit {SPLIT}, unseen altitudes {UNSEEN}\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
print("\nPSNR by altitude\n" + table[["model", "arm", *GROUPS]].round(2).to_string(index=False))
print("\n" + contrasts.round(3).to_string(index=False))
print("\n" + pd.DataFrame(info)[["split", "arm", "gaussians", "removed_per_step", "virtual_cameras", "train_minutes", "peak_GB"]].round(1).to_string(index=False))
print("\nExcess solid angle in the base models:", {i["split"]: i["excess"] for i in info if i["excess"]})
print("CHECKS:", checks)
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
say(f"E11.06 SPLIT {SPLIT} CELL DONE")
