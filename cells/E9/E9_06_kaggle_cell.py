# Cell E9.06 — MAIN TABLE WITH THE FROZEN GATE: delete only Gaussians above 0.03 steradian (E9.05)
# GPU T4 x2 strongly preferred (two jobs in parallel) | validation images only, test images never opened
# PART "seeds":  Kerbl seeds 1 and 2.              Input: E9.04 models (same session as E9.04/E9.05: run directly)
# PART "others": Kerbl seed 0, Mip-Splatting, Pixel-GS. Inputs: 4px-zeit-e0-e1-models and 4px-zeit-e11-02-models
# New session: R0.01, R0.02b, R0.03b, R0.03 first. Safe to rerun in the same session: finished arms are skipped.
PART = "seeds"          # "seeds" or "others"
#
#   base      the 30,000-iteration model (scored again here as a check)
#   ours      recipe of E9.03 plus the gate: opacity x solid angle must exceed 0.03 sr; caps 1,000 and 30 unchanged
#   control   deletes exactly as many Gaussians as ours at every step, ranking from training cameras only, no loss
# Mip-Splatting: solid angle and opacity are those of the Gaussian it renders, i.e. after its 3D filter; the filter stays frozen.
import hashlib, io, json, os, re, shutil, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
WORK, INPUT, TMP, DATA = Path("/kaggle/working"), Path("/kaggle/input"), Path("/tmp/e9_01"), Path("/tmp/e9_06")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E9/E9_06_{PART}"
MODELS = WORK / f"4px_zeit_E9_06_{PART}_models"
for p in (OUT, MODELS, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, FT_ITERS, K = "cuda", 1600, 900, 5000, 1000
FX = 0.853690 * W
METHODS = {"seeds": ["kb1", "kb2"], "others": ["kb0", "mip", "pix"]}[PART]
ARMS, TAU = ["ours", "control"], 0.03                      # "ours" also scores the base model at step -1
SOURCE = {"mip": ("Mip-Splatting", "https://github.com/autonomousvision/mip-splatting.git", "dda02ab5ecf45d6edb8c540d9bb65c7e451345a9", "kernel_size"),
          "pix": ("Pixel-GS", "https://github.com/zhengzhang01/Pixel-GS.git", "05c9d557aa3749bb1ff05e2627943afdd9c18ffd", "depth_threshold")}
NAME = {"kb0": "Kerbl seed 0", "kb1": "Kerbl seed 1", "kb2": "Kerbl seed 2", "mip": "Mip-Splatting", "pix": "Pixel-GS"}
BASE_SHA = {"kb1": "0a7f5c7b0d1d0bb755b8511ed6c9bb52a6c9704260ae23affbe1d95e813a4b22",
            "kb2": "e03b96b515da2a4e6efaae5e9d149fd1df3cca1210ad1e682ffc759bcaa68734",
            "mip": "cc8843abc4a73f503cdae7ec31dd6ff7f46e769baca5fb4536f4036e677d74d6",
            "pix": "3ab9cd77b99562779af436fa634474d4d0fa1f65dc2b760cfce4fd24631794fd"}
BASE_PSNR = {"kb0": 21.575, "kb1": 22.669, "kb2": 23.004, "mip": 23.494, "pix": 22.865}   # the check allows 0.05 dB
LOCKED = {"kb0": (22.472, 24.982), "kb1": (23.340, 24.821), "kb2": (23.994, 25.096), "mip": (23.896, 25.272), "pix": (22.995, 25.251)}   # control, ours without the gate
GROUPS = ["55m", "110m", "160m", "200m", "257m", "350m", "450m"]
# Rule fixed before the run, per base model: ours - control > 0 on validation with a block interval above 0,
# and ours at most 0.1 dB below the recipe without the gate.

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
        raise RuntimeError(f"{NAME[m]} model not found. Add its dataset as input (see the top of this cell).")
    if m == "kb0":
        BASE_SHA[m] = sha(BASE[m])
    print(f"{NAME[m]}: {BASE[m]}, SHA256 {BASE_SHA[m][:12]}")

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
    list(pool.map(prepare, [m for m in METHODS if m in SOURCE]))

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
OURS, SEED, TAU = arm == "ours", 100 * int(split[-1]) if KERBL else 0, cfg["tau"]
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
                model._features_rest.transpose(1, 2).flatten(1), model._opacity, model._scaling, model._rotation, *([model.filter_3D] if MIP else [])]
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
worker, cfg_file = DATA / "e9_06_worker.py", DATA / "e9_06_cfg.json"
worker.write_text(WORKER, encoding="utf-8"); shutil.copy(worker, OUT)
subprocess.run([sys.executable, "-c", "from lpipsPyTorch.modules.lpips import LPIPS; LPIPS('vgg', '0.1')"], cwd=REPO, check=True)
cfg_file.write_text(json.dumps({"repo": str(REPO), "ply": {m: str(BASE[m]) for m in METHODS}, "base_psnr": BASE_PSNR,
                                "code": {m: str(DATA / f"{m}_code") for m in METHODS}, "lib": {m: str(DATA / f"{m}_lib") for m in METHODS}, "tau": TAU, "poses": str(TMP / "poses.csv"), "fx": FX,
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

# ---------------------------------------------------------------- 5. table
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
        old = {"base": BASE_PSNR[s], "control": LOCKED[s][0], "ours": LOCKED[s][1]}[a]
        rows.append({"model": s, "arm": a, "val_PSNR": v["PSNR"].mean(), "without_gate": old, "SSIM": v["SSIM"].mean(), "LPIPS": v["LPIPS"].mean(), "min_PSNR": v["PSNR"].min(),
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
contrasts = pd.DataFrame([contrast(m, a, b) for m in METHODS for a, b in (("ours", "base"), ("ours", "control"), ("control", "base"))])
main = contrasts[contrasts["contrast"] == "ours - control"].set_index("model")
gated = table[table["arm"] == "ours"].set_index("model")
verdict = {m: ("WORKS" if main.loc[m, "PSNR"] > 0 and main.loc[m, "block_lo"] > 0 else "NOT SHOWN")
              + (", gate costs nothing" if gated.loc[m, "val_PSNR"] >= LOCKED[m][1] - 0.10 else ", GATE LOSES MORE THAN 0.1 dB") for m in METHODS}

table.to_csv(OUT / "E9_06_table.csv", index=False)
contrasts.to_csv(OUT / "E9_06_contrasts.csv", index=False)
(OUT / "E9_06_summary.json").write_text(json.dumps({"experiment": f"E9.06 gated recipe, {PART}", "tau": TAU, "verdict": verdict,
    "rule": "ours - control > 0 with block interval above 0, and ours >= recipe without gate - 0.1 dB, per base model", "arms": info, "base_sha256": BASE_SHA, "test_images_opened": 0}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E9_06_{PART}_results"), "zip", OUT))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n4px_zeit validation, 75 views\n" + table.drop(columns=GROUPS).round(3).to_string(index=False))
print("\nPSNR by altitude\n" + table[["model", "arm", *GROUPS]].round(2).to_string(index=False))
print("\n" + contrasts.round(3).to_string(index=False))
print("\n" + pd.DataFrame(info)[["split", "arm", "gaussians", "removed_per_step", "virtual_cameras", "train_minutes", "peak_GB"]].round(1).to_string(index=False))
print("\nExcess solid angle in the base models:", {i["split"]: i["excess"] for i in info if i["excess"]})
print("RULE:", verdict)
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
say("E9.06 CELL DONE")
