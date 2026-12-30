# Cell E9.09 — NOVELTY TEST: the flown path against the closest published ideas, inside the same recipe
# GPU T4 x2 | validation images only, test images never opened | no setting to change
# Uses every Kerbl model found among the inputs:
#   4px-zeit-e0-e1-models gives kb0      4px-zeit-e9-04-models gives kb1 and kb2
# New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Safe to rerun in the same session: finished arms are skipped.
#
#   unseen          no flight path: delete EVERY Gaussian whose centre lies in no training frustum (visibility rule of Nerfbusters,
#                   ICCV 2023), at the start and after 1000/2000/3000/4000 iterations, without limit and without gate
#   unseen_strict   the same, but only Gaussians that no training camera renders at all (centre + 3 sigma outside every frustum)
#   warp            no flight path, no deletion, no opacity loss: the published supervision of virtual views. In every iteration a camera
#                   between the training camera and one of its 4 nearest training cameras (placement of MS-GS, 2025) is rendered, and
#                   the training photo warped into it with its rendered depth is the target (masked L1, weight 1.0; BlockGaussian, 2026)
#   Not tested: our loss on cameras between nearest training images. On this survey they lie on the flight path (median 0.27 m).
# These are the published selection rules put into our fine-tuning, not reimplementations of the complete methods.
# Gaussians that no training camera renders receive no gradient, so deleting them is the strongest form of a penalty on them.
# Rules fixed before the run, on kb0, kb1 and kb2 pooled, against "full" of E9.07 (block interval):
#   "the flight path gives more than unseen space": full - unseen AND full - unseen_strict above 0 with intervals above 0.
#   "empty-space evidence gives more than warping photos into virtual views": full - warp above 0 with an interval above 0.
#   A rule that fails is reported, and the corresponding statement is not made in the paper.
import hashlib, io, json, os, re, shutil, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
WORK, INPUT, TMP, DATA = Path("/kaggle/working"), Path("/kaggle/input"), Path("/tmp/e9_01"), Path("/tmp/e9_09")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E9/E9_09_novelty"
for p in (OUT, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, FT_ITERS, K = "cuda", 1600, 900, 5000, 1000
FX = 0.853690 * W
METHODS = ["kb0", "kb1", "kb2"]                             # models that are not among the inputs are left out
ARMS = ["unseen", "unseen_strict", "warp"]
TAU = 0.03
NAME = {"kb0": "Kerbl seed 0", "kb1": "Kerbl seed 1", "kb2": "Kerbl seed 2", "mip": "Mip-Splatting", "pix": "Pixel-GS"}
BASE_SHA = {"kb1": "0a7f5c7b0d1d0bb755b8511ed6c9bb52a6c9704260ae23affbe1d95e813a4b22",
            "kb2": "e03b96b515da2a4e6efaae5e9d149fd1df3cca1210ad1e682ffc759bcaa68734",
            "mip": "cc8843abc4a73f503cdae7ec31dd6ff7f46e769baca5fb4536f4036e677d74d6",
            "pix": "3ab9cd77b99562779af436fa634474d4d0fa1f65dc2b760cfce4fd24631794fd"}
BASE_PSNR = {"kb0": 21.575, "kb1": 22.669, "kb2": 23.004, "mip": 23.494, "pix": 22.865}   # the check allows 0.05 dB
E9_07 = {"kb0": 24.653, "kb1": 24.809, "kb2": 25.076}         # "full" in E9.07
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
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, diff_gaussian_rasterization, fused_ssim"], check=True)
if shutil.disk_usage(WORK).free < 5 * 2**30:
    raise RuntimeError(f"Need 5 GB free in {WORK}.")

BASE, files = {}, [p for root in (INPUT, *WORK.glob("4px_zeit_E*_models")) for p in root.rglob("point_cloud.ply") if "iteration_30000" in p.as_posix()]
LIKELY = {"kb0": "/4px_zeit/model/", "kb1": "/seed1/", "kb2": "/seed2/", "mip": "/mip/", "pix": "/pix/"}
for m in METHODS:
    files.sort(key=lambda p: LIKELY[m] not in p.as_posix())     # likely file first
    if m == "kb0":                                             # its SHA256 was never recorded; the PSNR check below identifies it
        found = [p for p in files if LIKELY[m] in p.as_posix()]
        BASE[m] = found[0] if len(found) == 1 else None
    else:
        BASE[m] = next((p for p in files if sha(p) == BASE_SHA[m]), None)
    if BASE[m] is None:
        print(f"{NAME[m]}: not among the inputs, left out")
        continue
    if m == "kb0":
        BASE_SHA[m] = sha(BASE[m])
    print(f"{NAME[m]}: {BASE[m]}, SHA256 {BASE_SHA[m][:12]}")

METHODS = [m for m in METHODS if BASE[m] is not None]
if not METHODS:
    raise RuntimeError("No Kerbl model found. Add one of the two datasets as input (see the top of this cell).")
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

# ---------------------------------------------------------------- 2. worker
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
MIP, KERBL = split == "mip", split.startswith("kb")
# Metrics come from the Kerbl repo (as in every other experiment), model and renderer from the method's own repo.
sys.path.insert(0, cfg["repo"])
from lpipsPyTorch.modules.lpips import LPIPS
sys.path.pop(0)
sys.path[:0] = [cfg["repo"]] if KERBL else [cfg["lib"][split], cfg["code"][split]]
import scene
import diff_gaussian_rasterization
assert KERBL or diff_gaussian_rasterization.__file__.startswith(cfg["lib"][split]) and scene.__file__.startswith(cfg["code"][split])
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
assert arm in ("unseen", "unseen_strict", "warp")
UNSEEN, WARP, W_WARP = arm != "warp", arm == "warp", 1.0
SEED, TAU = 100 * int(split[-1]), cfg["tau"]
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
VR, VC = gpu(np.concatenate(VR)), gpu(np.concatenate(VC))      # flight path: used for the report below only, by no arm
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

# ---- virtual views of the warp arm
TRAIN_IDS = np.flatnonzero(is_train)
gap = np.linalg.norm(C_ALL[TRAIN_IDS][:, None] - C_ALL[TRAIN_IDS][None], axis=2)
np.fill_diagonal(gap, np.inf)
NEAR4 = dict(zip(TRAIN_IDS.tolist(), TRAIN_IDS[np.argsort(gap, axis=1)[:, :4]]))
PX = (torch.arange(W, device=DEV) + 0.5 - W / 2)[None].expand(H, W) / FX
PY = (torch.arange(H, device=DEV) + 0.5 - H / 2)[:, None].expand(H, W) / FX
def virtual_view(k, rng):
    """Camera between training camera k and one of its 4 nearest training cameras."""
    j, u = int(rng.choice(NEAR4[k])), rng.uniform(0, 1)
    qa, qb = Q[k] / np.linalg.norm(Q[k]), Q[j] / np.linalg.norm(Q[j])
    R, C = q2r(((1 - u) * qa + u * (qb if qa @ qb > 0 else -qb))[None])[0], (1 - u) * C_ALL[k] + u * C_ALL[j]
    m = np.eye(4); m[:3, :3] = R; m[:3, 3] = -R @ C
    view = gpu(m).transpose(0, 1)
    return SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view,
                           full_proj_transform=view @ PROJ, camera_center=gpu(C), image_name=poses["image"].iloc[k]), gpu(R), gpu(C)
def warp(photo, k, R, C, inverse_depth):
    """Photo of training camera k seen from the virtual camera, through the inverse depth rendered there; mask of valid pixels."""
    z = 1 / inverse_depth.clamp_min(1e-3)
    X = torch.stack([PX * z, PY * z, z], -1) @ R + C                                       # world
    X = (X - gpu(C_ALL[k])) @ gpu(R_ALL[k]).T
    d = X[..., 2].clamp_min(1e-3)
    grid = torch.stack([X[..., 0] / d * FX / (W / 2), X[..., 1] / d * FX / (H / 2)], -1)
    ok = (X[..., 2] > NEAR) & (grid.abs() < 1).all(-1) & (inverse_depth > 1e-3)
    return torch.nn.functional.grid_sample(photo[None], grid[None], mode="bilinear", padding_mode="border", align_corners=False)[0], ok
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
EXTRA = {} if KERBL else {"kernel_size": 0.1} if MIP else {"depth_threshold": 0.37 * float(EXTENT)}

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

@torch.no_grad()
def frusta():
    """Number of training frusta that contain the centre of each Gaussian (no occlusion, as in Nerfbusters)."""
    n = torch.zeros(len(model._xyz), dtype=torch.int32, device=DEV)
    for Rk, Ck in zip(TR, TC):
        p = (model._xyz - Ck) @ Rk.T
        n += (p[:, 2] > NEAR) & (p[:, 0].abs() <= TANX * p[:, 2]) & (p[:, 1].abs() <= TANY * p[:, 2])
    return n

def prune(ranking, k, step):
    """Delete the k highest-ranked Gaussians (all unseen ones for the unseen arms) and keep the Adam state of the others."""
    global ORIGINAL
    with torch.no_grad():
      if ranking.startswith("unseen"):
        keep = frusta() > 0 if ranking == "unseen" else solid_angles(TR, TC) > 0
        ids = torch.nonzero(~keep)[:, 0]
      else:
        a_train = solid_angles(TR, TC)
        area = {"excess": lambda: (solid_angles(VR, VC) - a_train).clamp_min(0),
                "corridor": lambda: solid_angles(VR, VC), "train_views": lambda: a_train}[ranking]()
        score = area * opacity()
        ids = torch.topk(score, k).indices
        ids = ids[score[ids] > TAU]                        # the gate
        keep = torch.ones(len(area), dtype=torch.bool, device=DEV); keep[ids] = False
    removed.append(pd.DataFrame({"step": step, "ranking": ranking, "id_30K": ORIGINAL[ids].cpu().numpy()}))
    ORIGINAL = ORIGINAL[keep]
    say(f"step {step}: {len(ids)} removed by {ranking}, limit {k or 'none'}")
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
role = poses["split"].to_numpy()
is_val = role == "val"
train_eval = np.flatnonzero(is_train)[::9]
eval_idx = np.concatenate([np.flatnonzero(is_val), train_eval])
rows = []
@torch.no_grad()
def evaluate(step, full):
    """Validation views and 1/9 of the training views; full adds SSIM and LPIPS on validation."""
    for k in eval_idx:
        img, ref = render(CAMS[k], model, pipe, BG)["render"], gt(k)
        r = {"split": split, "arm": arm, "step": step, "image": poses["image"].iloc[k], "group": poses["group"].iloc[k],
             "frame": poses["frame"].iloc[k], "role": role[k], "PSNR": (-10 * torch.log10(torch.mean((img - ref) ** 2))).item()}
        if full and role[k] != "train":
            r["SSIM"], r["LPIPS"] = ssim(img, ref).item(), lpips(img[None], ref[None]).item()
        rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(OUT / f"{tag}_per_view.csv", index=False)
    m = d[d["step"] == step].groupby("role")["PSNR"].mean()
    say(f"step {step}: val {m['val']:.3f} dB, train {m['train']:.3f} dB")

say(f"{len(TC)} training cameras; the {len(VC)} flight-path cameras are used by no arm, only for the report")
if arm == "unseen":
    evaluate(-1, True)                                     # 30,000-iteration model
    base = pd.DataFrame(rows).query("role == 'val'")["PSNR"].mean()
    if abs(base - cfg["base_psnr"][split]) > 0.05:
        raise RuntimeError(f"Base model scores {base:.3f} dB here, {cfg['base_psnr'][split]} dB earlier")
# Report only: how many training frusta contain the Gaussians that the flight path flags in the 30K model?
seen = {}
if arm == "unseen":
    with torch.no_grad():
        a_train, n_seen = solid_angles(TR, TC), frusta()
        flagged = (solid_angles(VR, VC) - a_train).clamp_min(0) * opacity()
        for t in (0.001, 0.01, 0.03, 0.1):
            n = n_seen[flagged > t]
            seen[f"above_{t:g}_sr"] = {"all": len(n), "in_0_frusta": int((n == 0).sum()), "in_1_to_5": int(((n > 0) & (n <= 5)).sum()),
                                       "in_more": int((n > 5).sum()), "never_rendered": int((a_train[flagged > t] == 0).sum())}
    say(f"flagged by the flight path, by number of training frusta: excess {json.dumps(seen)}")
if UNSEEN:
    prune(arm, 0, 0)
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
    if WARP:
        cam, Rv, Cv = virtual_view(k, path_rng)
        out = render(cam, model, pipe, BG)
        target, ok = warp(ref, k, Rv, Cv, out["depth"].reshape(H, W))
        loss = loss + W_WARP * ((out["render"] - target).abs().mean(0) * ok).sum() / ok.sum().clamp_min(1)
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    if it % 250 == 0:
        if not torch.isfinite(loss):
            raise RuntimeError("Loss is not finite")
        eta = (time.time() - t_train) / it * (ITERS - it) / 60
        say(f"iter {it}/{ITERS}, loss {loss.item():.4f}, {eta:.0f} min left")
    if it % CYCLE == 0 and it < ITERS:                      # no deletion after the last iteration
        if UNSEEN:
            prune(arm, 0, it)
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
    alpha = opacity()
    info = {"split": split, "arm": arm, "gaussians": len(alpha), "alpha_below_0.005": int((alpha < 0.005).sum()),
            "train_minutes": train_min, "peak_GB": torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0,
            "warp_weight": W_WARP if WARP else 0, "flagged_by_path": seen, "tau": TAU, "removed_per_step": {int(r["step"].iloc[0]): len(r) for r in removed if len(r)}, "removed": int(sum(len(r) for r in removed))}
(OUT / f"{tag}_done.json").write_text(json.dumps(info, indent=2))
say("ARM DONE")
'''
worker, cfg_file = DATA / "e9_09_worker.py", DATA / "e9_09_cfg.json"
worker.write_text(WORKER, encoding="utf-8"); shutil.copy(worker, OUT)
subprocess.run([sys.executable, "-c", "from lpipsPyTorch.modules.lpips import LPIPS; LPIPS('vgg', '0.1')"], cwd=REPO, check=True)
cfg_file.write_text(json.dumps({"repo": str(REPO), "ply": {m: str(BASE[m]) for m in METHODS}, "base_psnr": BASE_PSNR,
                                "tau": TAU, "poses": str(TMP / "poses.csv"), "fx": FX,
                                "gt": str(gt_file), "out": str(OUT), "models": str(DATA), "dev": DEV, "w": W, "h": H,
                                "iters": FT_ITERS, "k": K}))

# ---------------------------------------------------------------- 3. run, one arm per GPU
gpus = list(range(max(1, torch.cuda.device_count())))
todo = [(m, arm) for arm in ARMS for m in METHODS if not (OUT / f"{m}_{arm}_done.json").is_file()]
say(f"{len(gpus)} GPU(s); jobs: {todo}")
if len(gpus) == 1:
    print("WARNING: one GPU only; expect about twice the time.")
running, failed, shown = {}, [], {}
try:
    while running or todo:
        for g in gpus:
            if g not in running and todo:
                s, job = todo.pop(0)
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

# ---------------------------------------------------------------- 4. table
d = pd.concat([pd.read_csv(OUT / f"{s}_{a}_per_view.csv") for s in METHODS for a in ARMS])
info = [json.loads((OUT / f"{s}_{a}_done.json").read_text()) for s in METHODS for a in ARMS]
def views(s, arm, role="val"):
    arm, step = ("unseen", -1) if arm == "base" else (arm, FT_ITERS)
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

rng = np.random.default_rng(0)
def contrast(s, a, b):
    """Mean PSNR difference; 95% interval over blocks of up to 10 neighbouring validation images of one altitude."""
    x, y = views(s, a), views(s, b)
    e = x["PSNR"] - y["PSNR"]
    block = x["group"] + "_" + (x.groupby("group").cumcount() // 10).astype(str)
    g = e.groupby(block).agg(["sum", "size"]).to_numpy(float)
    pick = g[rng.integers(0, len(g), (5000, len(g)))].sum(1)
    boot = pick[:, 0] / pick[:, 1]
    return {"model": s, "contrast": f"{a} - {b}", "PSNR": e.mean(), "block_lo": np.percentile(boot, 2.5), "block_hi": np.percentile(boot, 97.5),
            "SSIM": (x["SSIM"] - y["SSIM"]).mean(), "LPIPS": (x["LPIPS"] - y["LPIPS"]).mean(), "worse_0.1": int((e < -0.1).sum()), "views": len(e), "blocks": len(g)}
contrasts = pd.DataFrame([contrast(m, a, b) for m in METHODS for a, b in [(x, "base") for x in ARMS]])

table.to_csv(OUT / "E9_09_table.csv", index=False)
contrasts.to_csv(OUT / "E9_09_contrasts.csv", index=False)
(OUT / "E9_09_summary.json").write_text(json.dumps({"experiment": "E9.09 flight path against the closest published ideas", "models": METHODS,
    "rule": "decided on kb0, kb1, kb2 pooled, block intervals: path beats unseen space if full (E9.07) - unseen and full - unseen_strict are both above 0; empty-space evidence beats photo warping if full - warp is above 0", "arms": info, "base_sha256": BASE_SHA, "test_images_opened": 0}, indent=2))
archive = Path(shutil.make_archive(str(WORK / ("4px_zeit_E9_09_" + "_".join(METHODS) + "_results")), "zip", OUT))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n4px_zeit validation, 75 views\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
print("\nPSNR by altitude\n" + table[["model", "arm", *GROUPS]].round(2).to_string(index=False))
print("\n" + contrasts.round(3).to_string(index=False))
print("\n" + pd.DataFrame(info)[["split", "arm", "gaussians", "removed_per_step", "train_minutes", "peak_GB"]].round(1).to_string(index=False))
print("\nGaussians flagged by the flight path in the 30K model, by number of training frusta that contain them")
for i in info:
    for t, n in i["flagged_by_path"].items():
        print(f"  {i['split']} {t}: {n}")
for m in METHODS:
    for a in ARMS:
        print(f"{m}: full (E9.07) - {a} = {E9_07[m] - views(m, a)['PSNR'].mean():+.3f} dB")
print("The rules are decided on the three models pooled.")
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
say(f"E9.09 {METHODS} CELL DONE")
