# Cell E9.03 — PRUNE / FINE-TUNE CYCLE (4 arms, 5,000 iterations each)
# Start: frozen Kerbl 30K | GPU T4 x2 preferred, T4 x1 works | validation only | test images never opened
# Run after R0.01, R0.02b, R0.03b, R0.03. Input: 4px-zeit-e0-e1-models. Internet: On.
# Safe to rerun in the same session: finished arms are skipped.
#
# Every arm deletes 1,000 Gaussians at the start, then 30 more after iterations 1000, 2000, 3000, 4000 and 5000.
#   ours_cycle     flight-path ranking + corridor opacity loss (the method)
#   control_cycle  same schedule, ranking from TRAINING cameras only, no loss
#   ours_noloss    flight-path ranking, no loss (differs from control_cycle only in the ranking)
#   ours_seed1     ours_cycle with another order of training views and virtual cameras
import hashlib, io, json, os, shutil, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
INPUT, WORK, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/e9_01")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / "3dgs_research/4px_zeit/E9/E9_03_cycle"
MODELS = WORK / "4px_zeit_E9_03_models"
for p in (OUT, MODELS, TMP):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, ITERS, K = "cuda", 1600, 900, 5000, 1000
ARMS = ["ours_cycle", "control_cycle", "ours_noloss", "ours_seed1"]
GROUPS = ["55m", "110m", "160m", "200m", "257m", "350m", "450m"]
START_PSNR = {"ours_cycle": 24.5768, "control_cycle": 22.7640, "ours_noloss": 24.5768, "ours_seed1": 24.5768}  # E8.02
# Rule fixed before the run; only the last iteration counts.
GO_PSNR, GO_257, GO_MARGIN, MAX_TRAIN_DROP = 24.5, 25.0, 0.30, 0.10

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def say(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)

# ---------------------------------------------------------------- 1. inputs
if DEV == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("Enable the GPU T4 accelerator.")
for i in range(torch.cuda.device_count()):
    free = torch.cuda.mem_get_info(i)[0] / 2**30
    if free < 12:
        raise RuntimeError(f"GPU {i} has only {free:.1f} GB free. Restart the kernel (files are kept), then run only this cell.")
if not (REPO / "gaussian_renderer/__init__.py").is_file():
    raise RuntimeError("Run R0.01, R0.02b, R0.03b and R0.03 first.")
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, diff_gaussian_rasterization, fused_ssim"], check=True)
if shutil.disk_usage(WORK).free < 4 * 2**30:
    raise RuntimeError("Need 4 GB free in /kaggle/working.")
plys = [p for p in INPUT.rglob("point_cloud.ply")
        if "iteration_30000" in p.parts and "4px" in str(p).lower()]
if len(plys) != 1:
    raise RuntimeError(f"Need exactly one 4px_zeit 30K PLY. Found: {plys}")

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
say("inputs ready")

gt_file, gt_done = TMP / "gt_uint8.npy", TMP / "gt.done"
if not gt_done.is_file():
    gt = np.lib.format.open_memmap(gt_file, mode="w+", dtype=np.uint8, shape=(len(poses), H, W, 3))
    def load(rows):
        with zipfile.ZipFile(data_zip) as z:
            for k in rows:
                raw = io.BytesIO(z.read("images/" + poses["image"].iloc[k]))
                gt[k] = np.array(Image.open(raw).convert("RGB").resize((W, H)))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(load, np.array_split(np.arange(len(poses)), 4)))
    gt.flush(); del gt
    gt_done.write_text("ok")
say(f"{len(poses)} train/val images ready")

sys.path.insert(0, str(REPO))
from lpipsPyTorch.modules.lpips import LPIPS
LPIPS("vgg", "0.1")          # download the weights once, before the workers start
say("LPIPS weights ready")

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

cfg, arm = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2]
sys.path.insert(0, cfg["repo"])
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from fused_ssim import fused_ssim
from lpipsPyTorch.modules.lpips import LPIPS
from utils.loss_utils import ssim
from utils.graphics_utils import focal2fov, getProjectionMatrix

DEV, W, H, ITERS, K = cfg["dev"], cfg["w"], cfg["h"], cfg["iters"], cfg["k"]
OUT, MODELS = Path(cfg["out"]), Path(cfg["models"])
FX = 0.853690 * W
TANX, TANY, NEAR, PI = W / (2 * FX), H / (2 * FX), 0.2, float(np.pi)
LAMBDA, MIN_SR, CYCLE, K_CYCLE, WARMUP = 0.05, 1e-3, ITERS // 5, 30, 200
OURS, LOSS, SEED = arm != "control_cycle", arm in ("ours_cycle", "ours_seed1"), 100 if arm == "ours_seed1" else 0
T0 = time.time()
torch.manual_seed(0)

def say(msg):
    print(f"{arm:13s} {(time.time() - T0) / 60:5.1f} min | {msg}", flush=True)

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
    sel = sel[np.argsort(poses["frame"].to_numpy()[sel])]
    x, q = poses["frame"].to_numpy(float)[sel], Q[sel].copy()
    for k in range(1, len(q)):
        if q[k] @ q[k-1] < 0:
            q[k] *= -1
    t = np.arange(x[0], x[-1] + 0.25, 0.5)
    VC.append(hermite(x, C_ALL[sel], t)); VR.append(q2r(hermite(x, q, t)))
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
model.load_ply(cfg["ply"])
ATTR = {"_xyz": None, "_features_dc": 0.0025, "_features_rest": 0.0025 / 20,
        "_opacity": 0.025, "_scaling": 0.005, "_rotation": 0.001}
centre = C_ALL[is_train].mean(0)
ATTR["_xyz"] = 0.0000016 * 1.1 * np.linalg.norm(C_ALL[is_train] - centre, axis=1).max()   # Kerbl final rate

@torch.no_grad()
def solid_angles(Rs, Cs):
    """Sigma-ellipsoid solid angle, max over cameras that see the Gaussian (same formula as E8.02)."""
    X, S = model._xyz, model.get_scaling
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
        ids = torch.topk(area * model.get_opacity[:, 0], k).indices
        keep = torch.ones(len(area), dtype=torch.bool, device=DEV); keep[ids] = False
    removed.append(pd.DataFrame({"step": step, "ranking": ranking, "id_30K": ORIGINAL[ids].cpu().numpy()}))
    ORIGINAL = ORIGINAL[keep]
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
val_idx = np.flatnonzero(~is_train)
eval_idx = np.concatenate([val_idx, np.flatnonzero(is_train)[::9]])
rows = []
@torch.no_grad()
def evaluate(step, full):
    for k in eval_idx:
        img, ref = render(CAMS[k], model, pipe, BG)["render"], gt(k)
        r = {"arm": arm, "step": step, "image": poses["image"].iloc[k], "group": poses["group"].iloc[k],
             "split": poses["split"].iloc[k], "PSNR": (-10 * torch.log10(torch.mean((img - ref) ** 2))).item()}
        if full and not is_train[k]:
            r["SSIM"], r["LPIPS"] = ssim(img, ref).item(), lpips(img[None], ref[None]).item()
        rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(OUT / f"{arm}_per_view.csv", index=False)
    m = d[d["step"] == step].groupby("split")["PSNR"].mean()
    say(f"step {step}: val {m['val']:.3f} dB, train {m['train']:.3f} dB")
    return m["val"]

if arm == "ours_cycle":
    evaluate(-1, True)                                     # frozen Kerbl 30K, same metric code
prune("excess" if OURS else "train_views", K, 0)
say(f"{len(model._xyz):,} Gaussians, {K} removed")
start = evaluate(0, True)
if cfg["check_start"] and abs(start - cfg["start_psnr"][arm]) > 0.02:
    raise RuntimeError(f"Start PSNR {start:.4f} does not match E8.02 ({cfg['start_psnr'][arm]})")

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
    if LOSS:
        if (it - 1) % CYCLE == 0:
            a_train = solid_angles(TR, TC).clamp_max(PI)
        v = int(path_rng.integers(len(VC)))
        w = solid_angles(VR[v:v+1], VC[v:v+1]).clamp_max(PI) - a_train
        ids = torch.nonzero(w > MIN_SR)[:, 0]
        loss = loss + LAMBDA * (model.get_opacity[ids, 0] * w[ids]).sum() / PI
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    if it % 250 == 0:
        if not torch.isfinite(loss):
            raise RuntimeError("Loss is not finite")
        eta = (time.time() - t_train) / it * (ITERS - it) / 60
        say(f"iter {it}/{ITERS}, loss {loss.item():.4f}, {eta:.0f} min left")
    if it == ITERS:
        evaluate(it - 1, False)                            # before the last deletion
    if it % CYCLE == 0:
        prune("corridor" if OURS else "train_views", K_CYCLE, it)
        if it < ITERS:
            evaluate(it, False)
train_min = (time.time() - t_train) / 60
evaluate(ITERS, True)
pd.concat(removed).to_csv(OUT / f"{arm}_removed.csv", index=False)

# ---- save
with torch.no_grad():
    for g in ("55m", "200m", "257m"):
        k = val_idx[np.flatnonzero(poses["group"].to_numpy()[val_idx] == g)[0]]
        img = (render(CAMS[k], model, pipe, BG)["render"].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(img).save(OUT / f"{arm}_{g}.jpg", quality=92)
    cols = [model._xyz, torch.zeros_like(model._xyz), model._features_dc.transpose(1, 2).flatten(1),
            model._features_rest.transpose(1, 2).flatten(1), model._opacity, model._scaling, model._rotation]
    table = np.ascontiguousarray(torch.cat([c.detach().cpu() for c in cols], 1).numpy().astype("<f4"))
    names = [(n, "<f4") for n in model.construct_list_of_attributes()]
    assert len(names) == table.shape[1]
    ply = MODELS / arm / f"iteration_{30000 + ITERS}" / "point_cloud.ply"
    ply.parent.mkdir(parents=True, exist_ok=True)
    if arm != "ours_seed1":
        PlyData([PlyElement.describe(table.view(names).reshape(-1), "vertex")]).write(str(ply))
    alpha = model.get_opacity[:, 0]
    info = {"arm": arm, "gaussians": len(alpha), "alpha_below_0.005": int((alpha < 0.005).sum()),
            "train_minutes": train_min, "peak_GB": torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0,
            "lambda": LAMBDA, "min_sr": MIN_SR, "virtual_cameras": len(VC), "removed": int(sum(len(r) for r in removed))}
(OUT / f"{arm}_done.json").write_text(json.dumps(info, indent=2))
say("ARM DONE")
'''
worker, cfg_file = TMP / "e9_03_worker.py", TMP / "cfg_03.json"
worker.write_text(WORKER, encoding="utf-8")
shutil.copy(worker, OUT / "e9_03_worker.py")
cfg_file.write_text(json.dumps({"repo": str(REPO), "ply": str(plys[0]), "poses": str(TMP / "poses.csv"),
                                "gt": str(gt_file), "out": str(OUT), "models": str(MODELS), "dev": DEV, "w": W, "h": H,
                                "iters": ITERS, "k": K, "start_psnr": START_PSNR, "check_start": True}))

# ---------------------------------------------------------------- 3. run the arms, one per GPU
gpus = list(range(max(1, torch.cuda.device_count())))
todo = [a for a in ARMS if not (OUT / f"{a}_done.json").is_file()]
say(f"{len(gpus)} GPU(s); arms to run: {todo}")
running, failed, shown = {}, [], {}
try:
    while todo or running:
        for g in gpus:
            if g not in running and todo:
                a = todo.pop(0)
                log = open(OUT / f"{a}.log", "w")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
                running[g] = (a, subprocess.Popen([sys.executable, str(worker), str(cfg_file), a],
                                                  stdout=log, stderr=subprocess.STDOUT, env=env), log)
        time.sleep(5)
        for g, (a, proc, log) in list(running.items()):
            code = proc.poll()
            lines = (OUT / f"{a}.log").read_text(errors="replace").splitlines()
            for line in lines[shown.get(a, 0):]:
                if "| step" in line or "removed" in line or "DONE" in line or ("| iter" in line and "00/" in line):
                    print(f"  gpu{g} {line}", flush=True)
            shown[a] = len(lines)
            if code is not None:
                log.close(); del running[g]
                if code != 0:
                    failed.append(a)
                    print(f"\nARM {a} FAILED (exit {code}). Last log lines:\n" + "\n".join(lines[-25:]), flush=True)
finally:
    for a, proc, log in running.values():
        proc.kill()
if failed:
    raise RuntimeError(f"Failed arms: {failed}. Send this output; finished arms are kept.")

# ---------------------------------------------------------------- 4. verdict
d = pd.concat([pd.read_csv(OUT / f"{a}_per_view.csv") for a in ARMS])
info = {a: json.loads((OUT / f"{a}_done.json").read_text()) for a in ARMS}
def views(arm, step, split):
    x = d[(d["arm"] == arm) & (d["step"] == step) & (d["split"] == split)].set_index("image")
    return x.sort_index()
def line(label, arm, step):
    v, t = views(arm, step, "val"), views(arm, step, "train")
    return {"model": label, "val_PSNR": v["PSNR"].mean(), "SSIM": v["SSIM"].mean(), "LPIPS": v["LPIPS"].mean(),
            "train_PSNR": t["PSNR"].mean(), **v.groupby("group")["PSNR"].mean().reindex(GROUPS).to_dict()}
table = pd.DataFrame([line("Kerbl 30K (frozen)", "ours_cycle", -1)] + [line(a, a, ITERS) for a in ARMS])
curve = d.groupby(["arm", "split", "step"])["PSNR"].mean().unstack("step")
train_by_alt = pd.DataFrame({a: views(a, ITERS, "train").groupby("group")["PSNR"].mean()
                             - views("ours_cycle", -1, "train").groupby("group")["PSNR"].mean() for a in ARMS}).reindex(GROUPS)

rng = np.random.default_rng(0)
def contrast(a, b):
    x, y = views(a, ITERS, "val"), views(b, ITERS, "val")
    e = x["PSNR"] - y["PSNR"]
    by_alt = e.groupby(x["group"]).mean().to_numpy()
    img = e.to_numpy()[rng.integers(0, len(e), (5000, len(e)))].mean(1)
    alt = by_alt[rng.integers(0, len(by_alt), (5000, len(by_alt)))].mean(1)
    return {"contrast": f"{a} - {b}", "mean": e.mean(), "img_lo": np.percentile(img, 2.5), "img_hi": np.percentile(img, 97.5),
            "alt_mean": by_alt.mean(), "alt_lo": np.percentile(alt, 2.5), "alt_hi": np.percentile(alt, 97.5),
            "views_worse_0.1": int((e < -0.1).sum())}
contrasts = pd.DataFrame([contrast("ours_noloss", "control_cycle"), contrast("ours_cycle", "ours_noloss"),
                          contrast("ours_cycle", "control_cycle"), contrast("ours_seed1", "ours_cycle")])
m = table.set_index("model")
c = contrasts.iloc[0]
drop = m.loc["ours_cycle", "train_PSNR"] - m.loc["Kerbl 30K (frozen)", "train_PSNR"]
checks = {"val >= 24.5": bool(m.loc["ours_cycle", "val_PSNR"] >= GO_PSNR), "257 m >= 25": bool(m.loc["ours_cycle", "257m"] >= GO_257),
          "ranking margin (ours_noloss - control_cycle) >= 0.3, image CI > 0": bool(c["mean"] >= GO_MARGIN and c["img_lo"] > 0),
          "train drop <= 0.10": bool(drop >= -MAX_TRAIN_DROP)}
verdict = "GO" if all(checks.values()) else "NO-GO"

table.to_csv(OUT / "E9_03_table.csv", index=False)
contrasts.to_csv(OUT / "E9_03_contrasts.csv", index=False)
train_by_alt.to_csv(OUT / "E9_03_train_change_by_altitude.csv")
summary = {"experiment": "E9.03 prune / fine-tune cycle", "verdict": verdict, "checks": checks,
           "train_change_ours_cycle": float(drop), "arms": info, "test_images_opened": 0,
           "primary_contrast": "ours_noloss - control_cycle (only the ranking differs)", "crgs_reference_val": 25.125568,
           "note": "K = 1000 (E8.02) and corridor K = 30 (E9.02) were chosen after seeing validation, so validation is development data."}
(OUT / "E9_03_summary.json").write_text(json.dumps(summary, indent=2))
archive = Path(shutil.make_archive(str(WORK / "4px_zeit_E9_03_results"), "zip", OUT))
Path(str(archive) + ".sha256").write_text(f"{sha(archive)}  {archive.name}\n")

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n" + table.round(3).to_string(index=False))
print("\nPSNR by step\n" + curve.round(3).to_string())
print("\nTrain PSNR change vs frozen Kerbl\n" + train_by_alt.round(2).to_string())
print("\n" + contrasts.round(3).to_string(index=False))
print("\n" + pd.DataFrame(info.values())[["arm", "gaussians", "removed", "alpha_below_0.005", "train_minutes", "peak_GB"]].round(1).to_string(index=False))
print("\nChecks:", checks)
print("VERDICT:", verdict)
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB")
print("MODELS:", MODELS)
say("E9.03 CELL DONE")
