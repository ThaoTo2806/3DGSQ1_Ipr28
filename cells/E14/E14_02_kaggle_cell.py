# Cell E14.02 — THE FROZEN RECIPE WITH THE CORRECT PRINCIPAL POINT, on the models trained again in E14.01
# GPU T4 x2 strongly preferred (two jobs in parallel) | validation images only, test images never opened
# Two independent runs (two accounts in parallel):
METHOD = "kerbl"      # "kerbl" or "mcmc"
# Input: 4px-zeit-e14-01-kerbl-models or 4px-zeit-e14-01-mcmc-models (and 4px-zeit-images).
# New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On. Safe to rerun in the same session: finished arms are skipped.
#
#   base      the 30,000-iteration model of E14.01 (scored again here as a check)
#   ours      the recipe of E9.06, every constant unchanged
#   control   deletes exactly as many Gaussians as ours at every step, ranking from training cameras only, no loss
# Only change to E9.06 / E9.12: the principal point of SfM, in the projection matrix and in the test "does this camera see the Gaussian".
# Rules fixed before the run (per-view mean over the two seeds, block interval):
#   1. "the recipe improves X" only if ours - control is above 0 with an interval above 0.
#   2. "ours is above X" only if rule 1 holds and ours - base is above 0 with an interval above 0.
#   3. "ours on Kerbl is above 3DGS-MCMC" only if ours (kerbl run) - 3DGS-MCMC (E14.01) is above 0 with an interval above 0 (computed afterwards).
#   Reported whatever the result, with the same differences without 200 m and 257 m next to them.
import hashlib, io, json, os, re, shutil, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
WORK, INPUT, TMP, DATA = Path("/kaggle/working"), Path("/kaggle/input"), Path("/tmp/e9_01"), Path("/tmp/e14_02")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E14/E14_02_{METHOD}"
MODELS = WORK / f"4px_zeit_E14_02_{METHOD}_models"
for p in (OUT, MODELS, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, FT_ITERS, K = "cuda", 1600, 900, 5000, 1000
FX = 0.853690 * W
VARIANTS = {METHOD: [f"{METHOD}_s0", f"{METHOD}_s1"]}
METHODS = [m for v in VARIANTS.values() for m in v]
ARMS, TAU = ["ours", "control"], 0.03                      # "ours" also scores the base model at step -1
BASE_SHA = {"kerbl_s0": "aa7a35a2a416e4c80fd3a16a78db4823cd3d1d30b7ce2fef2fe0410c7a9211fd",
            "kerbl_s1": "3cf65f20f8ef041b7209fa3bd31483fdf506398718efd9055bdeb4917cb99664",
            "mcmc_s0": "bad57efd16822b16ff32be08001b44f7d518ec3d450c2a4825643961947025e8",
            "mcmc_s1": "3ee71a024c515ef16f913963d0a860853368f7548863ecdbfc278c92b9c0991d"}
BASE_PSNR = {"kerbl_s0": 23.287, "kerbl_s1": 24.134, "mcmc_s0": 27.364, "mcmc_s1": 27.158}   # E14.01; the check allows 0.05 dB
PP = [2 * 1926.898896067714 / 3840 - 1, 2 * 1083.052554719904 / 2160 - 1]      # principal point of SfM, offset in normalised image coordinates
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
for m in METHODS:
    files.sort(key=lambda p: f"/{m}/" not in p.as_posix())     # likely file first
    BASE[m] = next((p for p in files if sha(p) == BASE_SHA[m]), None)
    if BASE[m] is None:
        raise RuntimeError(f"{m} model not found. Add 4px-zeit-e14-01-{METHOD}-models as input.")
    print(f"{m}: {BASE[m]}, SHA256 verified")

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
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

cfg, split, arm = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], sys.argv[3]
tag = f"{split}_{arm}"
sys.path.insert(0, cfg["repo"])
from lpipsPyTorch.modules.lpips import LPIPS
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from fused_ssim import fused_ssim
from utils.loss_utils import ssim
from utils.graphics_utils import focal2fov, getProjectionMatrix

DEV, W, H, ITERS, K = cfg["dev"], cfg["w"], cfg["h"], cfg["iters"], cfg["k"]
OUT, MODELS = Path(cfg["out"]), Path(cfg["models"])
FX, PP = cfg["fx"], cfg["pp"]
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
PROJ[2, 0] += PP[0]; PROJ[2, 1] += PP[1]                   # stored transposed; a point lands at f * X / Z + principal point
p = gpu([1.5, -0.7, 4.0, 1.0]) @ PROJ
if abs(float(p[0] / p[3]) - (1.5 / 4 / TANX + PP[0])) > 1e-5 or abs(float(p[1] / p[3]) - (-0.7 / 4 / TANY + PP[1])) > 1e-5:
    raise RuntimeError("Projection check failed")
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
        seen = (z > NEAR) & ((p[:, 0] + PP[0] * TANX * z).abs() <= TANX * z + 3 * smax) & ((p[:, 1] + PP[1] * TANY * z).abs() <= TANY * z + 3 * smax)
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
worker, cfg_file = DATA / "e14_02_worker.py", DATA / "e14_02_cfg.json"
worker.write_text(WORKER, encoding="utf-8"); shutil.copy(worker, OUT)
subprocess.run([sys.executable, "-c", "from lpipsPyTorch.modules.lpips import LPIPS; LPIPS('vgg', '0.1')"], cwd=REPO, check=True)
cfg_file.write_text(json.dumps({"repo": str(REPO), "ply": {m: str(BASE[m]) for m in METHODS}, "base_psnr": BASE_PSNR,
                                "tau": TAU, "poses": str(TMP / "poses.csv"), "fx": FX, "pp": PP,
                                "gt": str(gt_file), "out": str(OUT), "models": str(MODELS), "dev": DEV, "w": W, "h": H,
                                "iters": FT_ITERS, "k": K}))

# ---------------------------------------------------------------- 3. run, one arm per GPU
gpus = list(range(max(1, torch.cuda.device_count())))
todo = [(m, arm) for arm in ARMS for m in METHODS if not (OUT / f"{m}_{arm}_done.json").is_file()]
say(f"{len(gpus)} GPU(s); jobs: {todo}")
if len(gpus) == 1:
    print("WARNING: one GPU only; expect about twice the time.")
running, failed, shown = {}, [], {}
try:
    while running or any(t[1] == "ours" or (OUT / f"{t[0]}_ours_done.json").is_file() for t in todo):
        for g in gpus:
            ready = [t for t in todo if t[1] == "ours" or (OUT / f"{t[0]}_ours_done.json").is_file()]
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

# ---------------------------------------------------------------- 4. table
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
    one = [views(s, a)[["PSNR", "SSIM", "LPIPS"]] - views(s, b)[["PSNR", "SSIM", "LPIPS"]] for s in VARIANTS[v]]
    x = views(VARIANTS[v][0], a)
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
contrasts = pd.DataFrame([contrast(v, a, b, skip) for v in VARIANTS for a, b in (("ours", "control"), ("ours", "base"), ("control", "base"))
                          for skip in ((), ("200m", "257m"))])
def passes(v, name):
    c = contrasts[(contrasts["variant"] == v) & (contrasts["contrast"] == name) & (contrasts["views"] == "all")].iloc[0]
    return bool(c["PSNR"] > 0 and c["block_lo"] > 0)
verdict = {v: {f"1 recipe improves {v}": passes(v, "ours - control"),
               f"2 ours above {v}": passes(v, "ours - control") and passes(v, "ours - base")} for v in VARIANTS}

table.to_csv(OUT / "E14_02_table.csv", index=False)
contrasts.to_csv(OUT / "E14_02_contrasts.csv", index=False)
(OUT / "E14_02_summary.json").write_text(json.dumps({"experiment": f"E14.02 frozen recipe on {METHOD}, correct principal point", "pp_ndc": PP, "tau": TAU, "verdict": verdict,
    "rule": "1: ours - control > 0 with block interval above 0; 2: rule 1 and ours - base > 0 with block interval above 0; mean of two seeds", "arms": info, "base_sha256": {m: BASE_SHA[m] for m in METHODS}, "test_images_opened": 0}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E14_02_{METHOD}_results"), "zip", OUT))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n4px_zeit validation, 75 views\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
print("\nPSNR by altitude\n" + table[["model", "arm", *GROUPS]].round(2).to_string(index=False))
print("\n" + contrasts.round(3).to_string(index=False))
print("\n" + pd.DataFrame(info)[["split", "arm", "gaussians", "removed_per_step", "virtual_cameras", "train_minutes", "peak_GB"]].round(1).to_string(index=False))
print("\nExcess solid angle in the base models:", {i["split"]: i["excess"] for i in info if i["excess"]})
print("RULE:", verdict)
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
say(f"E14.02 {METHOD} CELL DONE")
