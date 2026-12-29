# Cell E13.02 — SECOND SCENE, AMtown03: Kerbl 3DGS (2 seeds), then the locked recipe and its control
# GPU T4 x2 strongly preferred (one seed per GPU) | validation images only, test images never opened
# Run after R0.01, R0.02b, R0.03b, R0.03. Internet: On.
# Input: the output of E13.01, as a Kaggle Dataset (ZIP or unpacked) or still in /kaggle/working.
# Safe to rerun in the same session: finished trainings and arms are skipped.
#
#   kerbl     official train.py, 30,000 iterations; densification pauses while the model has CAP Gaussians or more
#             (without the cap, both seeds ran out of 16 GB at iteration 12,000)
#   ours      locked recipe of E9.03, unchanged: 5,000 iterations, corridor loss, deletion ranked by virtual cameras
#   control   same deletion schedule, ranking from training cameras only, no loss
import hashlib, json, os, re, shutil, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

T0 = time.time()
WORK, INPUT, DATA = Path("/kaggle/working"), Path("/kaggle/input"), Path("/tmp/e13_02")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / "3dgs_research/AMtown03/E13/E13_02_recipe"
MODELS = WORK / "AMtown03_E13_02_models"
for p in (OUT, MODELS, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, ITERS, FT_ITERS, K = "cuda", 1600, 1350, 30000, 5000, 1000
SEEDS = ["seed0", "seed1"]                               # keep only "seed0" if there is one GPU
ARMS = ["ours", "control"]                                 # "ours" also scores the Kerbl model at step -1
COUNT, N_POINTS = {"train": 323, "val": 70, "test": 61, "buffer": 27}, 267443      # printed by E13.01
CAP = 5_000_000                                            # same cap for every method on this scene
MAX_DROP = 0.10                                            # rule fixed before the run: ours - kerbl >= -0.1 dB in every seed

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
for folder, need in ((WORK, 10), (DATA, 5)):
    if shutil.disk_usage(folder).free < need * 2**30:
        raise RuntimeError(f"Need {need} GB free in {folder}.")

def find_scene():
    for root in (WORK / "uavscenes_AMtown03", DATA / "scene", INPUT):
        for p in sorted(root.rglob("E13_01_summary.json")) if root.is_dir() else []:
            if (p.parent / "colmap/sparse/0/images.txt").is_file():
                return p.parent
SRC = find_scene()
if SRC is None:
    archive = next((p for root in (WORK, INPUT) if root.is_dir() for p in sorted(root.rglob("uavscenes_AMtown03_prepared*.zip"))), None)
    if archive is None:
        raise RuntimeError("Add the E13.01 output (uavscenes_AMtown03_prepared.zip) as a Kaggle input.")
    with zipfile.ZipFile(archive) as z:
        z.extractall(DATA / "scene")
    SRC = find_scene()
prep = json.loads((SRC / "E13_01_summary.json").read_text())
split = pd.read_csv(SRC / "split.csv")
if sha(SRC / "split.csv") != prep["split_sha256"] or split["split"].value_counts().to_dict() != COUNT or not all(prep["checks"].values()):
    raise RuntimeError("The scene differs from the E13.01 output that was approved")
cam = (SRC / "colmap/sparse/0/cameras.txt").read_text().split()
if cam[1] != "PINHOLE" or list(map(int, cam[2:4])) != prep["undistorted_size"]:
    raise RuntimeError(f"Unexpected camera: {cam}")
FX = float(cam[4]) * W / int(cam[2])
say(f"scene: {SRC}")

lines = [l.split() for l in (SRC / "colmap/sparse/0/images.txt").read_text().splitlines() if l.strip()]
poses = pd.DataFrame(lines, columns=["image_id", "qw", "qx", "qy", "qz", "tx", "ty", "tz", "camera_id", "image"])
poses = poses.merge(split, on="image", validate="one_to_one")
train_ids = set(poses.loc[poses["split"] == "train", "image_id"].astype(int))
poses = poses[poses["split"].isin(["train", "val"])].sort_values("order").rename(columns={"order": "frame"}).reset_index(drop=True)
poses["group"] = "80m"                                     # one flight level
poses.to_csv(DATA / "poses.csv", index=False)

gt_file, gt_done = DATA / "gt_uint8.npy", DATA / "gt.done"
if not gt_done.is_file():
    gt = np.lib.format.open_memmap(gt_file, mode="w+", dtype=np.uint8, shape=(len(poses), H, W, 3))
    def load(k):
        gt[k] = np.array(Image.open(SRC / "colmap/images" / poses["image"].iloc[k]).convert("RGB").resize((W, H)))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(load, range(len(poses))))
    gt.flush(); del gt
    gt_done.write_text("ok")

# ---------------------------------------------------------------- 2. COLMAP scene: training cameras, points seen by at least 2 of them
if not (DATA / "scene.done").is_file():
    sparse = DATA / "train/sparse/0"; sparse.mkdir(parents=True, exist_ok=True)
    link = DATA / "train/images"
    if not link.exists():
        link.symlink_to(SRC / "colmap/images")
    with open(sparse / "images.txt", "w") as g:
        for r in poses[poses["split"] == "train"].itertuples(index=False):
            g.write(" ".join(map(str, r[:10])) + "\n\n")   # empty observation line: Kerbl does not use it
    shutil.copyfile(SRC / "colmap/sparse/0/cameras.txt", sparse / "cameras.txt")
    pts, total = [], 0
    for line in open(SRC / "colmap/sparse/0/points3D.txt"):
        f = line.split(); total += 1
        if len(set(map(int, f[8::2])) & train_ids) >= 2:
            pts.append(f[1:7])
    if total != N_POINTS:
        raise RuntimeError(f"Expected {N_POINTS:,} points, found {total:,}")
    a = np.array(pts, dtype=np.float64)
    v = np.zeros(len(a), dtype=[(n, "f4") for n in ("x", "y", "z", "nx", "ny", "nz")] + [(n, "u1") for n in ("red", "green", "blue")])
    for i, n in enumerate(("x", "y", "z", "red", "green", "blue")):
        v[n] = a[:, i]
    PlyData([PlyElement.describe(v, "vertex")]).write(str(sparse / "points3D.ply"))
    (DATA / "scene.done").write_text(f"{len(a):,} of {total:,} initial points")
subprocess.run([sys.executable, "-c", "from lpipsPyTorch.modules.lpips import LPIPS; LPIPS('vgg', '0.1')"], cwd=REPO, check=True)
say(f"{len(train_ids)} training and {(poses['split'] == 'val').sum()} validation images, {(DATA / 'scene.done').read_text()}")

# ---------------------------------------------------------------- 3. workers
TRAINER = r'''
# Runs the unmodified train.py. Training images are kept as uint8 so that two trainings fit in RAM;
# train.py still receives the same float values (uint8 / 255).
import random, runpy, sys
import numpy as np
import torch
repo, seed, cap, count_file = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, repo)
import scene                       # must come first: scene and utils.camera_utils import each other
import utils.camera_utils as cu
GPU = "cuda" if torch.cuda.is_available() else "cpu"

class LeanCamera(cu.Camera):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if not bool((self.alpha_mask == 1).all()):
            raise RuntimeError("Unexpected alpha channel")
        self.alpha_mask = torch.ones(1, 1, 1)
    @property
    def original_image(self):
        return self._bytes.to(GPU).float() / 255.0
    @original_image.setter
    def original_image(self, x):
        self._bytes = (x * 255).round().byte().cpu()

cu.Camera = LeanCamera
if seed:                           # train.py always seeds with 0; seed 0 therefore stays exactly the official run
    import utils.general_utils as gu
    official = gu.safe_state
    def safe_state(silent):
        official(silent)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    gu.safe_state = safe_state
from scene.gaussian_model import GaussianModel
official_densify = GaussianModel.densify_and_prune
def densify_and_prune(self, max_grad, *rest):
    """At the cap no Gaussian is cloned or split; pruning goes on, and growth resumes once the count is below the cap."""
    before = len(self.get_xyz)
    official_densify(self, float("inf") if before >= cap else max_grad, *rest)
    with open(count_file, "a") as f:
        f.write(f"{before},{len(self.get_xyz)}\n")
GaussianModel.densify_and_prune = densify_and_prune
sys.argv = [repo + "/train.py"] + sys.argv[5:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''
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
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from fused_ssim import fused_ssim
from lpipsPyTorch.modules.lpips import LPIPS
from utils.loss_utils import ssim
from utils.graphics_utils import focal2fov, getProjectionMatrix

DEV, W, H, ITERS, K = cfg["dev"], cfg["w"], cfg["h"], cfg["iters"], cfg["k"]
OUT, MODELS = Path(cfg["out"]), Path(cfg["models"])
FX = cfg["fx"]
TANX, TANY, NEAR, PI = W / (2 * FX), H / (2 * FX), 0.2, float(np.pi)
LAMBDA, MIN_SR, CYCLE, K_CYCLE, WARMUP = 0.05, 1e-3, ITERS // 5, 30, 200
OURS, SEED = arm.startswith("ours"), 100 * int(split[-1])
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

say(f"{len(TC)} training cameras, {len(VC)} virtual cameras ({n_path} on flight paths)")
if arm == "ours":
    evaluate(-1, True)                                     # frozen Kerbl 30K, same metric code
    excess = solid_angles(VR, VC) - solid_angles(TR, TC)   # report only: does this scene show the effect at all?
    excess = {f"above_{t:g}_sr": int((excess * model.get_opacity[:, 0] > t).sum()) for t in (0.001, 0.01, 0.1, 1.0)}
    say(f"Gaussians whose opacity x excess solid angle is {excess}; none removed yet")
if arm != "kerbl_ft":
    prune("excess" if OURS else "train_views", K, 0)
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
        loss = loss + LAMBDA * (model.get_opacity[ids, 0] * w[ids]).sum() / PI
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    if it % 250 == 0:
        if not torch.isfinite(loss):
            raise RuntimeError("Loss is not finite")
        eta = (time.time() - t_train) / it * (ITERS - it) / 60
        say(f"iter {it}/{ITERS}, loss {loss.item():.4f}, {eta:.0f} min left")
    if it % CYCLE == 0 and it < ITERS:                      # no deletion after the last iteration
        if arm != "kerbl_ft":
            prune("corridor" if OURS else "train_views", K_CYCLE, it)
        evaluate(it, False)
train_min = (time.time() - t_train) / 60
evaluate(ITERS, True)
if removed:
    pd.concat(removed).to_csv(OUT / f"{tag}_removed.csv", index=False)

# ---- save
with torch.no_grad():
    for k in np.flatnonzero(is_val)[5::20]:
        img = (render(CAMS[k], model, pipe, BG)["render"].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(img).save(OUT / f"{tag}_{poses['frame'].iloc[k]:03d}.jpg", quality=92)
    cols = [model._xyz, torch.zeros_like(model._xyz), model._features_dc.transpose(1, 2).flatten(1),
            model._features_rest.transpose(1, 2).flatten(1), model._opacity, model._scaling, model._rotation]
    table = np.ascontiguousarray(torch.cat([c.detach().cpu() for c in cols], 1).numpy().astype("<f4"))
    names = [(n, "<f4") for n in model.construct_list_of_attributes()]
    assert len(names) == table.shape[1]
    ply = MODELS / split / arm / f"iteration_{30000 + ITERS}" / "point_cloud.ply"
    ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(table.view(names).reshape(-1), "vertex")]).write(str(ply))
    alpha = model.get_opacity[:, 0]
    info = {"split": split, "arm": arm, "gaussians": len(alpha), "alpha_below_0.005": int((alpha < 0.005).sum()),
            "train_minutes": train_min, "peak_GB": torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0,
            "lambda": LAMBDA, "min_sr": MIN_SR, "virtual_cameras": len(VC), "excess": excess if arm == "ours" else None, "removed": int(sum(len(r) for r in removed))}
(OUT / f"{tag}_done.json").write_text(json.dumps(info, indent=2))
say("ARM DONE")
'''
trainer, worker, cfg_file = DATA / "trainer.py", DATA / "e13_02_worker.py", DATA / "cfg.json"
trainer.write_text(TRAINER, encoding="utf-8"); worker.write_text(WORKER, encoding="utf-8")
shutil.copy(trainer, OUT); shutil.copy(worker, OUT)

def ply_of(s):
    return MODELS / "kerbl" / s / f"point_cloud/iteration_{ITERS}/point_cloud.ply"

def counts_of(s):
    return OUT / f"{s}_gaussian_counts.csv"                # one line per densification step (every 100 iterations)

def command(s, job):
    if job != "train":
        return [sys.executable, str(worker), str(cfg_file), s, job]
    shutil.rmtree(MODELS / "kerbl" / s, ignore_errors=True)                      # leftovers of an interrupted run
    counts_of(s).write_text("before,after\n")
    return [sys.executable, str(trainer), str(REPO), s[-1], str(CAP), str(counts_of(s)), "-s", str(DATA / "train"), "-m", str(MODELS / "kerbl" / s),
            "--iterations", str(ITERS), "--resolution", str(W), "--data_device", "cpu", "--sh_degree", "3",
            "--lambda_dssim", "0.2", "--save_iterations", str(ITERS), "--test_iterations", "-1", "--disable_viewer"]

cfg_file.write_text(json.dumps({"repo": str(REPO), "ply": {s: str(ply_of(s)) for s in SEEDS}, "poses": str(DATA / "poses.csv"), "fx": FX,
                                "gt": str(gt_file), "out": str(OUT), "models": str(MODELS / "finetuned"), "dev": DEV, "w": W, "h": H,
                                "iters": FT_ITERS, "k": K}))

# ---------------------------------------------------------------- 4. run, one job per GPU: train, then the arms of that seed
gpus = list(range(max(1, torch.cuda.device_count())))
def arms_left(s):
    return [(s, arm) for arm in ARMS if not (OUT / f"{s}_{arm}_done.json").is_file()]
todo, later = [], []
for s in SEEDS:
    if (OUT / f"{s}_trained.json").is_file() and ply_of(s).is_file():
        later += arms_left(s)
    else:
        for old in OUT.glob(f"{s}_*_done.json"):                       # arms of a model that no longer exists
            old.unlink()
        todo.append((s, "train"))
todo += later
say(f"{len(gpus)} GPU(s); jobs: {todo}")
if len(gpus) == 1:
    print("WARNING: one GPU only; a full run may take 8 hours or more.")
running, failed, shown = {}, [], {}
try:
    while todo or running:
        for g in gpus:
            if g not in running and todo:
                s, job = todo.pop(0)
                log = open(OUT / f"{s}_{job}.log", "w")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                running[g] = (s, job, time.time(), log, subprocess.Popen(command(s, job), cwd=REPO, stdout=log,
                                                                       stderr=subprocess.STDOUT, env=env))
                say(f"gpu{g} {s}: {job} started")
        time.sleep(5)
        for g, (s, job, start, log, proc) in list(running.items()):
            code = proc.poll()
            text = (OUT / f"{s}_{job}.log").read_text(errors="replace")
            steps = re.findall(rf"(\d+)/{ITERS} \[", text[-4000:])
            if job == "train" and steps:
                it = int(steps[-1])
                if it // 2500 > shown.get(s, 0):
                    shown[s] = it // 2500
                    loss = re.findall(r"(?<!Depth )Loss=([\d.]+)", text[-4000:])
                    n = counts_of(s).read_text().split()[-1].split(",")[-1]
                    say(f"gpu{g} {s}: iter {it}/{ITERS}, loss {loss[-1] if loss else '?'}, {n} Gaussians, "
                        f"{(time.time() - start) / it * (ITERS - it) / 60:.0f} min left")
            if job != "train":
                lines = text.splitlines()
                for line in lines[shown.get((s, job), 0):]:
                    if "| step" in line or "removed" in line or "virtual" in line or "excess" in line or "DONE" in line:
                        print(f"  gpu{g} {line}", flush=True)
                shown[s, job] = len(lines)
            if code is None:
                continue
            log.close(); del running[g]
            if code != 0 or (job == "train" and not ply_of(s).is_file()):
                failed.append(f"{s} {job}")
                tail = "\n".join(text.replace("\r", "\n").splitlines()[-25:])
                print(f"\n{s} {job} FAILED (exit {code}). Last log lines:\n{tail}", flush=True)
                continue
            if job == "train":
                say(f"gpu{g} {s}: training done")
                (OUT / f"{s}_trained.json").write_text(json.dumps({"minutes": (time.time() - start) / 60, "sha256": sha(ply_of(s))}))
                todo += arms_left(s)
finally:
    for s, job, start, log, proc in running.values():
        proc.kill()
if failed:
    raise RuntimeError(f"Failed: {failed}. Send this output; finished jobs are kept.")

# ---------------------------------------------------------------- 5. table
d = pd.concat([pd.read_csv(OUT / f"{s}_{a}_per_view.csv") for s in SEEDS for a in ARMS])
info = [json.loads((OUT / f"{s}_{a}_done.json").read_text()) for s in SEEDS for a in ARMS]
def views(s, arm, role="val"):
    arm, step = ("ours", -1) if arm == "kerbl" else (arm, FT_ITERS)
    return d[(d["split"] == s) & (d["arm"] == arm) & (d["step"] == step) & (d["role"] == role)].set_index("image").sort_values("frame")
rows = []
for s in SEEDS:
    for a in ["kerbl", *ARMS]:
        v, t = views(s, a), views(s, a, "train")
        if len(v) != COUNT["val"]:
            raise RuntimeError(f"{s} {a}: {len(v)} validation views")
        rows.append({"seed": s, "arm": a, "val_PSNR": v["PSNR"].mean(), "SSIM": v["SSIM"].mean(), "LPIPS": v["LPIPS"].mean(), "min_PSNR": v["PSNR"].min(),
                     "below_18dB": int((v["PSNR"] < 18).sum()), "train_PSNR": t["PSNR"].mean(), "gap": t["PSNR"].mean() - v["PSNR"].mean()})
table = pd.DataFrame(rows)

rng = np.random.default_rng(0)
def contrast(s, a, b):
    """Mean PSNR difference; 95% interval over the validation blocks (10 consecutive images each)."""
    x, y = views(s, a), views(s, b)
    e = x["PSNR"] - y["PSNR"]
    g = e.groupby(x["frame"] // 10).mean().to_numpy()
    boot = g[rng.integers(0, len(g), (5000, len(g)))].mean(1)
    return {"seed": s, "contrast": f"{a} - {b}", "PSNR": e.mean(), "block_lo": np.percentile(boot, 2.5), "block_hi": np.percentile(boot, 97.5),
            "SSIM": (x["SSIM"] - y["SSIM"]).mean(), "LPIPS": (x["LPIPS"] - y["LPIPS"]).mean(), "worse_0.1": int((e < -0.1).sum()), "views": len(e), "blocks": len(g)}
contrasts = pd.DataFrame([contrast(s, a, b) for s in SEEDS for a, b in (("ours", "kerbl"), ("ours", "control"), ("control", "kerbl"))])
harm = contrasts.loc[contrasts["contrast"] == "ours - kerbl", "PSNR"]
verdict = "NO HARM" if (harm >= -MAX_DROP).all() else "HARM"

table.to_csv(OUT / "E13_02_table.csv", index=False)
contrasts.to_csv(OUT / "E13_02_contrasts.csv", index=False)
shutil.copy(SRC / "E13_01_summary.json", OUT)
summary = {"experiment": "E13.02 AMtown03", "verdict": verdict, "rule": f"ours - kerbl >= -{MAX_DROP} dB in every seed", "arms": info, "test_images_opened": 0,
           "kerbl_30K": {s: json.loads((OUT / f"{s}_trained.json").read_text()) for s in SEEDS}, "initial_points": (DATA / "scene.done").read_text(), "gaussian_cap": CAP,
           "source": prep["source"], "seeds": SEEDS}
(OUT / "E13_02_summary.json").write_text(json.dumps(summary, indent=2))
archive = Path(shutil.make_archive(str(WORK / "AMtown03_E13_02_results"), "zip", OUT))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nAMtown03 validation, 70 views\n" + table.round(3).to_string(index=False))
print("\n" + contrasts.round(3).to_string(index=False))
print("\n" + pd.DataFrame(info)[["split", "arm", "gaussians", "removed", "virtual_cameras", "train_minutes", "peak_GB"]].round(1).to_string(index=False))
print("\nExcess solid angle in the Kerbl models:", {i["split"]: i["excess"] for i in info if i["excess"]})
print("RULE:", verdict)
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
say("E13.02 CELL DONE")
