# Cell E16.01 — ANGULAR COMPLETION: Gaussians lend each other the viewing directions they have not seen (first test of a new method)
# GPU T4 x2 (one seed per GPU) | validation images only, test images never opened | no setting to change | no full retraining needed
# Input: 4px-zeit-e15-04-affine-models (and 4px-zeit-images). New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On.
#
# Idea. Each Gaussian has 48 colour coefficients over viewing direction, but an orbiting UAV sees it from a few bands of directions only; the other directions are
# unconstrained, and that is where the best model so far makes its largest detail errors (E15.06). A Gaussian of the same material elsewhere in the scene HAS
# been seen from the missing directions. So: learn the reflectance law (one per scene or per material class; mean and full covariance of the coefficients, relative to
# brightness) from ALL Gaussians by EM with missing directions, then let every Gaussian keep what its own photos determine and take the rest from the law.
# The image is linear in the colours, so each update is a closed-form minimiser of an upper bound (tomography style): no learning rate.
# Base: 3DGS-MCMC + one colour matrix per image (E15.04 affine). Geometry, opacity and colour matrices stay frozen in every arm.
#   control  same colour solver, no prior                                     -> what the solver alone gives
#   ridge    prior with zero mean, one strength per coefficient               -> usual penalty on view dependence, strength learned from the data
#   blind    same shrinkage per degree as ridge, equal for all Gaussians      -> without per-Gaussian observability (stage A only)
#   global   completion with one law for the whole scene (mean + full covariance)
#   classes  completion with 16 material classes
#   ours     global or classes, whichever the OTHER altitudes prefer
# Stage A: closed form, no photo used again, four noise levels. The noise level of an arm is chosen leaving one altitude out, so an altitude never picks its own.
# Stage B: 3 sweeps over the training photos with the noise level that stage A prefers and with a level 10 times lower, chosen again leaving one altitude out.
# Rules fixed before the run (validation PSNR, mean of 2 seeds, block interval):
#   1. ours(B) - control(B) > 0, ours(B) - ridge(B) > 0 AND, in stage A, ours - blind > 0, all intervals above 0 -> completion across Gaussians works
#   2. ours(B) - base >= 0.2 dB with an interval above 0                             -> worth building into the training itself
#   Both hold: next cell trains with it from scratch. Rule 1 fails: the idea is dropped.
import base64, hashlib, io, json, os, shutil, subprocess, sys, threading, time, urllib.request, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
WORK, INPUT, DATA = Path("/kaggle/working"), Path("/kaggle/input"), Path("/tmp/e16_01")
REPO = WORK / "3DGSQ1_Ipr28"
OUT, MODELS = WORK / "3dgs_research/4px_zeit/E16/E16_01_angular", WORK / "4px_zeit_E16_01_models"
for p in (OUT, MODELS, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H = "cuda", 1600, 900
METHODS = ["affine_s0", "affine_s1"]
BASE_SHA = {"affine_s0": "d44f12d923609ecb890830fdcdc43b451c8050ade00600308b7b4408e2554038",
            "affine_s1": "2c4f74976001ce9c863c66927beb09e31067a0cd9a184118ef36ca6a88a98979"}
BASE_PSNR = {"affine_s0": 28.802, "affine_s1": 28.701}         # E15.04, on undistorted photos; the check allows 0.05 dB
LENS = {"k1": 0.00672664101134626, "f": 0.8536903027190873, "cx": 0.5017965875176339, "cy": 0.5014132197777333}      # E15.04
FX, PP = LENS["f"] * W, [2 * LENS["cx"] - 1, 2 * LENS["cy"] - 1]
GROUPS, NOISE = ["55m", "110m", "160m", "200m", "257m", "350m", "450m"], [6e-4, 6e-3, 6e-2, 6e-1]      # squared training error, x 1 to x 1000 (errors of neighbouring pixels are not independent)
# Learned 3x4 colour matrices of E15.04 (x 10000) for all views; a validation view has the matrix interpolated between its neighbours in flight
COLOUR = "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"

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
if DEV == "cuda" and min(torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())) / 2**30 < 13:
    raise RuntimeError("A GPU has less than 13 GB free. Restart the kernel (files are kept), then run only this cell.")
if not (REPO / "gaussian_renderer/__init__.py").is_file():
    raise RuntimeError("Run R0.01, R0.02b, R0.03b and R0.03 first.")
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, diff_gaussian_rasterization, cv2"], check=True)
if shutil.disk_usage(DATA).free < 12 * 2**30:
    raise RuntimeError(f"Need 12 GB free in {DATA}.")
BASE, files = {}, [p for root in (INPUT, *WORK.glob("4px_zeit_E*_models")) for p in root.rglob("point_cloud.ply") if "iteration_30000" in p.as_posix()]
for m in METHODS:
    files.sort(key=lambda p: f"/{m}/" not in p.as_posix())     # likely file first
    BASE[m] = next((p for p in files if sha(p) == BASE_SHA[m]), None)
    if BASE[m] is None:
        raise RuntimeError(f"{m} model not found. Add 4px-zeit-e15-04-affine-models as input.")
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
ROWS = np.arange(len(poses)); poses.to_csv(DATA / "poses.csv", index=False)
M_ = np.frombuffer(zlib.decompress(base64.b64decode(COLOUR)), "<i2").reshape(2, len(ROWS), 3, 4) / 1e4
np.save(DATA / "colour.npy", M_)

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

import cv2
cv2.setNumThreads(1)
def undistort(job):                                            # as in E15.04: undistorted at full size, then reduced
    with zipfile.ZipFile(data_zip) as z:
        for n in job:
            a = np.asarray(Image.open(io.BytesIO(z.read("images/" + poses["image"].iloc[ROWS[n]]))).convert("RGB")); h, w = a.shape[:2]
            f, cx, cy = LENS["f"] * w, LENS["cx"] * w, LENS["cy"] * h
            x, y = np.meshgrid((np.arange(w) + 0.5 - cx) / f, (np.arange(h) + 0.5 - cy) / f); s = 1 + LENS["k1"] * (x * x + y * y)
            mx, my = (x * s * f + cx - 0.5).astype(np.float32), (y * s * f + cy - 0.5).astype(np.float32)
            photo[n] = np.array(Image.fromarray(cv2.remap(a, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)).resize((W, H)))
if not (DATA / "photo.done").is_file():
    photo = np.lib.format.open_memmap(DATA / "photo.npy", mode="w+", dtype=np.uint8, shape=(len(ROWS), H, W, 3))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(undistort, np.array_split(np.arange(len(ROWS)), 4)))
    photo.flush(); (DATA / "photo.done").write_text("ok")
photo = np.load(DATA / "photo.npy", mmap_mode="r")
info = poses.iloc[ROWS][["image", "group", "frame", "split"]].reset_index(drop=True); is_val = (info["split"] == "val").to_numpy()
say(f"{is_val.sum()} validation and {(~is_val).sum()} training photos ready")


# ---------------------------------------------------------------- 2. worker: observability, prior, solver, scoring
WORKER = r'''
# One seed on one GPU. Geometry and opacity are frozen; only the 48 colour coefficients of each Gaussian change, so the image is LINEAR in the unknowns.
import json, math, os, sys, time
from types import SimpleNamespace
stage, m, ply, cfg_file = sys.argv[1:]
cfg = json.load(open(cfg_file)); sys.path.insert(0, cfg["repo"])
import numpy as np
import pandas as pd
import torch
import gaussian_renderer
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import focal2fov, getProjectionMatrix
from utils.sh_utils import eval_sh
DEV, W, H, FX, PP, DATA, OUT = cfg["dev"], cfg["W"], cfg["H"], cfg["FX"], cfg["PP"], cfg["data"], cfg["out"]
torch.manual_seed(0); T0 = time.time()
say = lambda s: print(f"[{(time.time() - T0) / 60:5.1f}] {s}", flush=True)
RAW = {}
class Rasterizer(gaussian_renderer.GaussianRasterizer):        # the installed renderer clamps to [0, 1]; here the image before the clamp is needed
    def forward(self, *a, **k):
        r = super().forward(*a, **k); RAW["image"] = r[0]; return r
gaussian_renderer.GaussianRasterizer = Rasterizer
poses, photo = pd.read_csv(cfg["poses"]), np.load(DATA + "/photo.npy", mmap_mode="r")
val, train = np.flatnonzero(poses["split"] == "val"), np.flatnonzero(poses["split"] == "train")
MAT = np.load(DATA + "/colour.npy")[int(m[-1])]
gpu = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)
fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
proj[2, 0] += PP[0]; proj[2, 1] += PP[1]
pipe, bg = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False), torch.zeros(3, device=DEV)
def camera(k):
    p = poses.iloc[k]; q = np.array([p.qw, p.qx, p.qy, p.qz], float); w, x, y, z = q / np.linalg.norm(q); t = np.array([p.tx, p.ty, p.tz], float)
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    M = np.eye(4); M[:3, :3], M[:3, 3] = R, t; view = gpu(M).transpose(0, 1)
    return SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view, full_proj_transform=view @ proj, camera_center=gpu(-R.T @ t), image_name=p["image"])
CAM = {int(k): camera(k) for k in range(len(poses))}
model = GaussianModel(3); model.load_ply(ply); model.active_sh_degree = 3
for n in ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"):
    getattr(model, n).requires_grad_(False)
XYZ, C0 = model.get_xyz, model.get_features.clone(); N = len(XYZ)             # C0: N x 16 x 3
def basis(xyz, k):
    d = torch.nn.functional.normalize(xyz - CAM[k].camera_center, dim=1)
    return eval_sh(3, torch.eye(16, device=DEV)[None], d[:, None, :])[:, 0]
def paint(C, k):
    out = torch.empty(N, 3, device=DEV)
    for a in torch.arange(N, device=DEV).split(500000):
        out[a] = torch.einsum("nb,nbc->nc", basis(XYZ[a], k), C[a])
    return (out + 0.5).clamp_min(0)
def target(k):
    """Photo in the colour space of the model: the learned matrix of E15.04 is undone."""
    y, M = torch.tensor(np.array(photo[k]), device=DEV).float().permute(2, 0, 1) / 255, gpu(MAT[k])
    return torch.einsum("ij,jhw->ihw", torch.linalg.inv(M[:, :3]), y - M[:, 3, None, None])
IU = torch.triu_indices(16, 16, device=DEV)
def full(g):
    A = torch.zeros(len(g), 16, 16, dtype=torch.float64, device=DEV); A[:, IU[0], IU[1]] = g.double(); A[:, IU[1], IU[0]] = g.double(); return A
def sweep(C=None):
    """One pass over the training views. Without C: observability G = sum over views of (pixel weight) x b b^T.  With C: gradient sum of b x (weighted residual)."""
    acc = torch.zeros((N, 136) if C is None else (N, 16, 3), device=DEV); sq = n = 0
    for k in train:
        c = (torch.ones(N, 3, device=DEV) if C is None else paint(C, k)).requires_grad_(True)
        gaussian_renderer.render(CAM[int(k)], model, pipe, bg, override_color=c); img = RAW["image"]
        if C is None:
            loss = img[0].sum()
        else:
            r = img - target(k); loss = -0.5 * (r ** 2).sum(); sq += float((r.detach() ** 2).sum()); n += r.numel()
        g = torch.autograd.grad(loss, c)[0]; i = torch.nonzero(g.abs().sum(1) > 1e-6)[:, 0]
        for a in i.split(300000):
            b = basis(XYZ[a], k)
            acc[a] += g[a, :1] * b[:, IU[0]] * b[:, IU[1]] if C is None else b[:, :, None] * g[a][:, None, :]
    return acc, (sq / n if n else None)
def score(C, name, full_metrics=False):
    rows = []
    with torch.no_grad():
        for k in val:
            gaussian_renderer.render(CAM[int(k)], model, pipe, bg, override_color=paint(C, k)); M = gpu(MAT[k])
            img = (torch.einsum("ij,jhw->ihw", M[:, :3], RAW["image"]) + M[:, 3, None, None]).clamp(0, 1)
            ref = torch.tensor(np.array(photo[k]), device=DEV).float().permute(2, 0, 1) / 255
            r = {"arm": name, "seed": int(m[-1]), "image": poses["image"].iloc[k], "group": poses["group"].iloc[k], "frame": int(poses["frame"].iloc[k]), "PSNR": float(-10 * torch.log10(((img - ref) ** 2).mean()))}
            if full_metrics:
                r["SSIM"], r["LPIPS"] = float(ssim(img, ref)), float(lpips(img[None], ref[None]))
            rows.append(r)
    d = pd.DataFrame(rows); say(f"{m} {name}: val {d['PSNR'].mean():.3f} dB"); return d

# ---- the prior: reflectance law of each material class, learned from all Gaussians although each one saw only some directions
ALB = (0.5 + 0.28209479177387814 * C0[:, 0]).clamp(0.02, 1.5); BRIGHT = ALB.mean(1).clamp_min(0.05)      # brightness scales the view-dependent part
def classes(K):
    if K == 1:
        return torch.zeros(N, dtype=torch.long, device=DEV)
    x = torch.cat([BRIGHT.log()[:, None] * 0.5, ALB / ALB.sum(1, keepdim=True) * 4], 1); pool = x[torch.randperm(N, device=DEV)[:100000]]; mu = pool[:K].clone()
    for _ in range(25):
        a = torch.cdist(pool, mu).argmin(1)
        for j in range(K):
            if (a == j).any():
                mu[j] = pool[a == j].mean(0)
    return torch.cat([torch.cdist(q, mu).argmin(1) for q in x.split(500000)])
def learn_prior(kind, noise, G):
    """EM with missing directions. z = (view-dependent coefficients) / brightness ~ Normal(mean, cov) per class. Returns class, mean (K x 15 x 3), inverse covariance."""
    K = cfg["classes"] if kind == "classes" else 1; lab = classes(K); weight = G[:, 0]; ok = weight > cfg["min_weight"]
    mean, prec = torch.zeros(K, 15, 3, dtype=torch.float64, device=DEV), torch.zeros(K, 15, 15, dtype=torch.float64, device=DEV)
    for j in range(K):
        i = torch.nonzero(ok & (lab == j))[:, 0]
        if len(i) < 300:
            i = torch.nonzero(ok)[:, 0]
        i = i[torch.randperm(len(i), device=DEV)[:max(20000, 160000 // K)]]
        A = full(G[i]); s = BRIGHT[i].double(); z = C0[i, 1:].double() / s[:, None, None]
        info = (A[:, 1:, 1:] - A[:, 1:, :1] @ A[:, :1, 1:] / A[:, :1, :1].clamp_min(1e-6)) * (s ** 2)[:, None, None] / noise      # constant colour left free
        S, mu = torch.diag((z ** 2).mean((0, 2)) + 1e-8), torch.zeros(15, 3, dtype=torch.float64, device=DEV)
        for _ in range(cfg["em_steps"]):
            P = torch.linalg.inv(S); V = torch.linalg.inv(info + P); post = V @ (info @ z + (P @ mu)[None])
            if kind != "ridge":
                mu = post.mean(0)
            e = post - mu; S = torch.einsum("nac,nbc->ab", e, e) / (3 * len(i)) + V.mean(0)
            S = torch.diag(torch.diagonal(S)) if kind == "ridge" else S
            S = (S + S.T) / 2 + (1e-3 * torch.diagonal(S).mean() + 1e-7) * torch.eye(15, dtype=torch.float64, device=DEV)      # keeps the inverse finite
        mean[j], prec[j] = mu, torch.linalg.inv(S)
    return lab, mean, prec
def step(C, G, g, noise, prior):
    """Exact minimiser of a separable upper bound of  |photo - render|^2 / noise + prior  (weights of a pixel sum to at most 1): no learning rate."""
    out = torch.empty_like(C)
    for a in torch.arange(N, device=DEV).split(100000):
        A = full(G[a]) + 1e-1 * torch.eye(16, dtype=torch.float64, device=DEV); rhs = torch.zeros(len(a), 16, 3, dtype=torch.float64, device=DEV) if g is None else g[a].double()
        if prior is not None:
            lab, mean, prec = prior; s = BRIGHT[a].double()[:, None, None]; P = noise * prec[lab[a]] / s ** 2
            A[:, 1:, 1:] += P; rhs[:, 1:] -= P @ (C[a, 1:].double() - s * mean[lab[a]])
        out[a] = C[a] + torch.linalg.solve(A, rhs).float()
    return out
def blind(C, Cp):
    """Ablation: the same amount of shrinkage per degree, but equal for all Gaussians."""
    out = C.clone()
    for lo, hi in ((1, 4), (4, 9), (9, 16)):
        out[:, lo:hi] *= (C[:, lo:hi] * Cp[:, lo:hi]).sum() / (C[:, lo:hi] ** 2).sum()
    return out

g_file = f"{DATA}/{m}_G.pt"
if stage == "A":
    d = [score(C0, "base")]
    if abs(d[0]["PSNR"].mean() - cfg["base_psnr"][m]) > cfg["tolerance"]:
        raise RuntimeError(f"{m} scores {d[0]['PSNR'].mean():.3f} dB here, {cfg['base_psnr'][m]} dB in E15.04")
    G, _ = sweep(); torch.save(G, g_file); say("observability ready")
    for t in cfg["noise"]:
        for kind in ("ridge", "global", "classes"):
            C = step(C0, G, None, t, learn_prior(kind, t, G)); d.append(score(C, f"{kind}@{t:g}"))
            if kind == "ridge":
                d.append(score(blind(C0, C), f"blind@{t:g}"))
    pd.concat(d).to_csv(f"{OUT}/{m}_A.csv", index=False)
else:
    from utils.loss_utils import ssim
    from lpipsPyTorch.modules.lpips import LPIPS
    lpips = LPIPS("vgg", "0.1").to(DEV).eval(); G = torch.load(g_file, map_location=DEV); d, log = [score(C0, "base", True)], {}
    for kind, t in [("control", 1.0)] + [(kind, t) for kind in ("ridge", "global", "classes") for t in cfg["levels"][kind]]:
        name = kind if kind == "control" else f"{kind}@{t:g}"; prior = None if kind == "control" else learn_prior(kind, t, G); C = C0 if prior is None else step(C0, G, None, t, prior); log[name] = []
        for it in range(cfg["sweeps"]):
            g, mse = sweep(C); log[name].append(-10 * math.log10(mse)); C = step(C, G, g, t, prior)
        say(f"{m} {name}: training PSNR before each sweep {np.round(log[name], 3).tolist()}"); d.append(score(C, name, True))
        if kind in ("global", "classes"):
            np.save(f"{cfg['models']}/{m}_{name}_colours.npy", C.cpu().numpy().astype(np.float16)); torch.save([p.cpu() for p in prior[1:]], f"{OUT}/{m}_{name}_prior.pt")
    pd.concat(d).to_csv(f"{OUT}/{m}_B.csv", index=False); json.dump(log, open(f"{OUT}/{m}_train_log.json", "w"))
open(f"{OUT}/{m}_{stage}.done", "w").write("ok")
'''
(DATA / "worker.py").write_text(WORKER)
CFG = {"repo": str(REPO), "dev": DEV, "W": W, "H": H, "FX": FX, "PP": PP, "data": str(DATA), "out": str(OUT), "models": str(MODELS), "poses": str(DATA / "poses.csv"),
       "base_psnr": BASE_PSNR, "tolerance": 0.05, "noise": NOISE, "classes": 16, "em_steps": 12, "min_weight": 5.0, "sweeps": 3, "levels": {}}
def run(stage):
    """Both seeds in parallel, one per GPU (one after the other on a single GPU)."""
    cfg = DATA / f"cfg_{stage}.json"; cfg.write_text(json.dumps(CFG)); n = max(1, torch.cuda.device_count()); failed = []
    def lane(ms):
        for i, m in ms:
            if (OUT / f"{m}_{stage}.done").is_file():
                say(f"{m} stage {stage}: already done"); continue
            p = subprocess.Popen([sys.executable, "-u", str(DATA / "worker.py"), stage, m, str(BASE[m]), str(cfg)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % n)),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"); last = []
            for line in p.stdout:
                last = (last + [line.rstrip()])[-40:]
                if line.startswith("["):
                    say(f"gpu{i % n} stage {stage} {line.strip()}")
            if p.wait():
                failed.append(m); print("\n".join(last))
    jobs = list(enumerate(METHODS)); lanes = [threading.Thread(target=lane, args=(jobs[k::n],)) for k in range(min(n, len(jobs)))]
    [x.start() for x in lanes]; [x.join() for x in lanes]
    if failed:
        raise RuntimeError(f"Stage {stage} failed for {failed}. Send this output.")
    return pd.concat([pd.read_csv(OUT / f"{m}_{stage}.csv") for m in METHODS], ignore_index=True)

# ---------------------------------------------------------------- 3. comparison: block bootstrap, blocks of 10 consecutive views within a video
def difference(a, b, c="PSNR", skip=()):
    x = a.merge(b, on=["seed", "image", "group", "frame"], suffixes=("", "_b")).sort_values(["seed", "group", "frame"]); x = x[~x["group"].isin(skip)]
    e = x[c] - x[c + "_b"]; key = x["group"] + "_" + (x.groupby(["seed", "group"]).cumcount() // 10).astype(str)
    q = e.groupby(key).agg(["sum", "size"]).to_numpy(float); r = q[np.random.default_rng(0).integers(0, len(q), (5000, len(q)))].sum(1); r = r[:, 0] / r[:, 1]
    return [round(float(v), 3) for v in (e.mean(), *np.percentile(r, [2.5, 97.5]))]
A = run("A"); arm, at = lambda d, n: d[d["arm"] == n], lambda d, h: d[d["group"] == h]
gain, chosen, held = {}, {}, {}
for kind in ("blind", "ridge", "global", "classes"):
    t = pd.concat({n: arm(A, f"{kind}@{n:g}").set_index(["seed", "image"])["PSNR"] for n in NOISE}, axis=1); g = t.index.get_level_values(1).str.split("_").str[0]
    b = arm(A, "base").set_index(["seed", "image"])["PSNR"]; gain[kind] = t.sub(b, axis=0).mean(); chosen[kind] = float(gain[kind].idxmax())
    held[kind] = pd.concat([at(arm(A, f"{kind}@{t[g != h].mean().idxmax():g}"), h) for h in GROUPS])       # altitude h does not choose its own level
t = {n: arm(A, n) for k in ("global", "classes") for n in [f"{k}@{x:g}" for x in NOISE]}
held["ours"] = pd.concat([at(t[max(t, key=lambda n: t[n][t[n]["group"] != h]["PSNR"].mean())], h) for h in GROUPS])
print("\nStage A, closed form: gain over the base by noise level (dB)\n" + pd.DataFrame(gain).T.round(3).to_string())
stage_a = {k: difference(held[k], arm(A, "base")) for k in held}
print("\nStage A, noise level chosen on the other altitudes: gain over the base\n" + "\n".join(f"  {k:7s} {v}" for k, v in stage_a.items()), flush=True)
ours_blind = difference(held["ours"], held["blind"]); print("  ours - blind", ours_blind, flush=True)
CFG["levels"] = {k: [chosen[k], chosen[k] / 10] for k in ("ridge", "global", "classes")}     # the sweeps refit the photos, so a weaker prior may be enough
B = run("B"); ARMS = ["base", "control", "ridge", "global", "classes", "ours"]
every = B.groupby("arm")[["PSNR", "SSIM", "LPIPS"]].mean(); print("\nStage B, every arm and level\n" + every.round(3).to_string())
pool = {k: [f"{k}@{t:g}" for t in v] for k, v in CFG["levels"].items()}; pool["ours"] = pool["global"] + pool["classes"]
for kind, names in pool.items():                                # again, altitude h does not choose its own level or number of classes
    B = pd.concat([B] + [at(arm(B, max(names, key=lambda n: B[(B["arm"] == n) & (B["group"] != h)]["PSNR"].mean())), h).assign(arm=kind) for h in GROUPS])
table = B.groupby("arm")[["PSNR", "SSIM", "LPIPS"]].mean().reindex(ARMS).join(B.pivot_table(index="arm", columns="group", values="PSNR")[GROUPS])
print("\nStage B, level chosen on the other altitudes (scores on undistorted photos)\n" + table.round(3).to_string())
pairs = [("control", "base"), ("ridge", "base"), ("global", "base"), ("ours", "base"), ("ours", "control"), ("ours", "ridge"), ("classes", "global")]
D = {f"{a} - {b}": {"PSNR": difference(arm(B, a), arm(B, b)), "without_110m": difference(arm(B, a), arm(B, b), skip=("110m",)), "SSIM": difference(arm(B, a), arm(B, b), "SSIM"), "LPIPS": difference(arm(B, a), arm(B, b), "LPIPS")} for a, b in pairs}
print("\nDifferences: mean [95% block interval]\n" + pd.DataFrame(D).T.to_string())
rule1 = all(D[k]["PSNR"][1] > 0 for k in ("ours - control", "ours - ridge")) and ours_blind[1] > 0; rule2 = D["ours - base"]["PSNR"][0] >= 0.2 and D["ours - base"]["PSNR"][1] > 0
print(f"\nRULE 1 (completion across Gaussians works): {rule1}\nRULE 2 (worth building into training): {rule2}")
(OUT / "E16_01_summary.json").write_text(json.dumps({"experiment": "E16.01 angular completion", "chosen_noise": chosen, "stage_A_held_out": stage_a, "stage_A_ours_minus_blind": ours_blind, "stage_A_gain": {k: {f"{n:g}": float(x) for n, x in v.items()} for k, v in gain.items()},
    "levels_B": CFG["levels"], "stage_B_every_level": json.loads(every.to_json(orient="index")), "stage_B": json.loads(table.to_json(orient="index")), "differences": D, "rule_1": bool(rule1), "rule_2": bool(rule2), "settings": {k: CFG[k] for k in ("classes", "em_steps", "min_weight", "sweeps")}, "test_images_opened": 0}, indent=2))
archive = Path(shutil.make_archive(str(WORK / "4px_zeit_E16_01_results"), "zip", OUT))
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}"); print("MODELS:", MODELS)
say("E16.01 CELL DONE")
