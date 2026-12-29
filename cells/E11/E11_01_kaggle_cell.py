# Cell E11.01 — LOCKED RECIPE ON A SECOND SCENE (CharmLH, 190 training views, 22 held-out views, 6 buffer views unused)
# GPU T4 x2 preferred | run after R0.01, R0.02b, R0.03b, R0.03 | Internet: On
# Input (saves about 2.3 hours): the dataset made from CharmLH_Kerbl_block_v1_models.zip.
# Without it, the cell trains the Kerbl model again. Safe to rerun in the same session: finished parts are skipped.
#
#   ours         locked recipe of E9.03, every constant unchanged (no tuning on this scene)
#   ours_seed1   same recipe, different random order
#   control      same deletion schedule, ranking from training cameras only, no loss
#   kerbl_ft     5,000 more iterations, nothing deleted
# v2 (29/12): the video holds several takes; virtual cameras are placed inside each take, never across a cut.
# The 22 held-out views were already scored once for Kerbl (C2.02). They are scored once per arm here, after the last iteration.
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
INPUT, WORK, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/e11")
REPO, DATA = WORK / "3DGSQ1_Ipr28", WORK / "3dgs_data"
SCENE = DATA / "CharmLH_pinhole"
OUT = WORK / "3dgs_research/CharmLH/E11/E11_01"
MODELS = WORK / "CharmLH_E11_01_models"
for p in (OUT, MODELS, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, ITERS, FT_ITERS, K = "cuda", 1600, 30000, 5000, 1000
ARMS = ["ours", "control", "ours_seed1", "kerbl_ft"]
KERBL_GAUSSIANS, KERBL_PSNR = 2599136, 19.2659                        # E6A.01 and C2.02
# Rule fixed before the run: the recipe must do no harm on a scene it was not tuned on.
MAX_DROP, MAX_TRAIN_DROP = 0.10, 0.10

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def say(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)

# ---------------------------------------------------------------- 1. checks
if DEV == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("Enable the GPU T4 accelerator.")
for i in range(torch.cuda.device_count()):
    free = torch.cuda.mem_get_info(i)[0] / 2**30
    if free < 12:
        raise RuntimeError(f"GPU {i} has only {free:.1f} GB free. Restart the kernel (files are kept), then run only this cell.")
if not (REPO / "gaussian_renderer/__init__.py").is_file():
    raise RuntimeError("Run R0.01, R0.02b, R0.03b and R0.03 first.")
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, diff_gaussian_rasterization, fused_ssim"], check=True)
if shutil.disk_usage(WORK).free < 8 * 2**30:
    raise RuntimeError("Need 8 GB free in /kaggle/working.")

def gaussians_in(ply):
    with open(ply, "rb") as f:
        found = re.search(rb"element vertex (\d+)", f.read(400))
    return int(found.group(1)) if found else 0
retrained = MODELS / f"kerbl/point_cloud/iteration_{ITERS}/point_cloud.ply"
found = [p for p in [*INPUT.rglob("point_cloud.ply"), *(WORK / "3dgs_reproduction").rglob("point_cloud.ply")]
         if p.parent.name == f"iteration_{ITERS}" and gaussians_in(p) == KERBL_GAUSSIANS]
kerbl = found[0] if found else retrained
say(f"Kerbl model: {kerbl}" if found else "Kerbl model of CharmLH not found in the inputs: it will be trained first (about 2.3 hours more)")

# ---------------------------------------------------------------- 2. scene: same preparation as C0.01, C0.01b and C0.02
spec = importlib.util.spec_from_file_location("colmap_reader", REPO / "scene/colmap_loader.py")
reader = importlib.util.module_from_spec(spec); spec.loader.exec_module(reader)
if not SCENE.is_dir():
    archive = DATA / "CharmLH_drive.zip"
    if not archive.is_file():
        try:
            import gdown
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
            import gdown
        part = str(archive) + ".part"
        if gdown.download(id="1xF4N9eSi2T0f5XwAoTulO7H5gpRMPvmI", output=part, quiet=True) is None:
            raise RuntimeError("Drive download failed")
        Path(part).rename(archive)
    say("CharmLH downloaded")
    raw, conv = TMP / "raw", TMP / "converted"
    shutil.rmtree(raw, ignore_errors=True); shutil.rmtree(conv, ignore_errors=True); conv.mkdir()
    with zipfile.ZipFile(archive) as z:
        model = [m for m in z.namelist() if m.endswith("sparse/0/images.bin") and "__MACOSX" not in m]
        if len(model) != 1:
            raise RuntimeError(f"Expected one sparse/0/images.bin, found {model}")
        prefix = model[0][:-len("sparse/0/images.bin")]
        def extract(rel):
            target = raw / rel; target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(prefix + rel))
        for n in ("cameras.bin", "images.bin", "points3D.bin"):
            extract("sparse/0/" + n)
        for v in reader.read_extrinsics_binary(str(raw / "sparse/0/images.bin")).values():
            extract("images/" + v.name)
    if shutil.which("colmap") is None:
        subprocess.run("apt-get update -qq && apt-get install -y -qq --no-install-recommends colmap > /dev/null", shell=True, check=True)
    say("undistorting images")
    done = subprocess.run(["colmap", "image_undistorter", "--image_path", str(raw / "images"), "--input_path", str(raw / "sparse/0"),
                           "--output_path", str(conv), "--output_type", "COLMAP"], capture_output=True, text=True,
                          env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
    if done.returncode:
        raise RuntimeError("colmap failed:\n" + (done.stdout + done.stderr)[-2000:])
    (conv / "sparse/0").mkdir(exist_ok=True)
    for p in (conv / "sparse").glob("*.bin"):
        p.rename(conv / "sparse/0" / p.name)
    shutil.copytree(conv, TMP / "copy", dirs_exist_ok=True)
    shutil.move(str(TMP / "copy"), str(SCENE))
    shutil.rmtree(raw); shutil.rmtree(conv)

cams = reader.read_intrinsics_binary(str(SCENE / "sparse/0/cameras.bin"))
rows = []
for v in reader.read_extrinsics_binary(str(SCENE / "sparse/0/images.bin")).values():
    c = cams[v.camera_id]
    fx, fy = (c.params[0], c.params[0]) if c.model == "SIMPLE_PINHOLE" else c.params[:2]
    rows.append({"image": v.name, "frame": int(re.search(r"(\d+)$", Path(v.name).stem).group(1)), "group": "flight",
                 **dict(zip(("qw", "qx", "qy", "qz"), v.qvec)), **dict(zip(("tx", "ty", "tz"), v.tvec)), "camera_id": v.camera_id,
                 "fx": fx, "fy": fy, "width": c.width, "height": c.height,
                 "fovx": 2 * np.arctan(c.width / (2 * fx)), "fovy": 2 * np.arctan(c.height / (2 * fy))})
poses = pd.DataFrame(rows).sort_values("frame").reset_index(drop=True)
if len(poses) != 218 or poses["frame"].duplicated().any():
    raise RuntimeError("Expected 218 registered images with unique frame numbers")
poses["split"] = "train"
poses.loc[95:122, "split"] = "buffer"
poses.loc[98:119, "split"] = "held_out"
ho = poses[poses["split"] == "held_out"]
if (Path(ho["image"].iloc[0]).stem, Path(ho["image"].iloc[-1]).stem) != ("charm_LH_00181", "charm_LH_00202"):
    raise RuntimeError("The split differs from C0.02")
poses["h"] = (poses["height"] / (poses["width"] / W)).astype(int)      # same rounding as Kerbl's loader
if poses["h"].nunique() != 1:
    raise RuntimeError(f"Images have different sizes: {poses['h'].unique()}. Send this output.")
H = int(poses["h"].iloc[0])
# CharmLH is an edited video. A cut is a jump between neighbouring frames of more than 5 median steps, or more than 3 missing frames;
# the flight path is never interpolated across a cut.
quat = poses[["qw", "qx", "qy", "qz"]].to_numpy(); t = poses[["tx", "ty", "tz"]].to_numpy()
centre = np.array([-reader.qvec2rotmat(q).T @ v for q, v in zip(quat, t)])
gap = np.diff(poses["frame"])
step = np.linalg.norm(np.diff(centre, axis=0), axis=1)
cut = (step > 5 * np.median(step)) | (gap > 4)
poses["group"] = [f"take{i}" for i in np.r_[0, np.cumsum(cut)]]
say("takes: " + ", ".join(f"{g} frames {v['frame'].min()}-{v['frame'].max()} ({len(v)})" for g, v in poses.groupby("group", sort=False)))
if (poses[poses["split"] == "train"].groupby("group").size() < 3).any():
    raise RuntimeError("A take has fewer than 3 training views. Send this output.")
poses = poses[poses["split"] != "buffer"].reset_index(drop=True)
poses.to_csv(TMP / "poses.csv", index=False); poses.to_csv(OUT / "poses.csv", index=False)
gt_file, gt_done = TMP / "gt_uint8.npy", TMP / "gt.done"
if not gt_done.is_file():
    gt = np.lib.format.open_memmap(gt_file, mode="w+", dtype=np.uint8, shape=(len(poses), H, W, 3))
    def load(k):
        gt[k] = np.array(Image.open(SCENE / "images" / poses["image"].iloc[k]).convert("RGB").resize((W, H)))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(load, range(len(poses))))
    gt.flush(); del gt
    gt_done.write_text("ok")
say(f"scene ready: {(poses['split'] == 'train').sum()} training and {len(ho)} held-out views, {W}x{H}")

sys.path.insert(0, str(REPO))
from lpipsPyTorch.modules.lpips import LPIPS
LPIPS("vgg", "0.1")          # download the weights once, before the workers start

# ---------------------------------------------------------------- 3. Kerbl model, only if it was not found
if not found and not (OUT / "kerbl_trained.json").is_file():
    train = poses[poses["split"] == "train"]
    src = TMP / "train_scene"; (src / "sparse/0").mkdir(parents=True, exist_ok=True)
    if not (src / "images").exists():
        (src / "images").symlink_to(SCENE / "images")
    shutil.copy(SCENE / "sparse/0/points3D.bin", src / "sparse/0")
    cols = ["qw", "qx", "qy", "qz", "tx", "ty", "tz", "camera_id", "image"]
    with open(src / "sparse/0/images.txt", "w") as f:
        for i, r in enumerate(train[cols].itertuples(index=False), 1):
            f.write(" ".join(map(str, [i, *r])) + "\n\n")
    with open(src / "sparse/0/cameras.txt", "w") as f:
        for i in train["camera_id"].unique():
            c = cams[i]
            p = c.params if c.model == "PINHOLE" else [c.params[0], *c.params]
            f.write(" ".join(map(str, [i, "PINHOLE", c.width, c.height, *p])) + "\n")
    shutil.rmtree(MODELS / "kerbl", ignore_errors=True)
    start, last = time.time(), 0
    with open(OUT / "kerbl_train.log", "w") as log:
        proc = subprocess.Popen([sys.executable, str(REPO / "train.py"), "-s", str(src), "-m", str(MODELS / "kerbl"), "--iterations", str(ITERS),
                                 "--save_iterations", str(ITERS), "--test_iterations", "-1", "--resolution", str(W), "--data_device", "cpu",
                                 "--disable_viewer"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
        try:
            while proc.poll() is None:
                time.sleep(5)
                steps = re.findall(rf"(\d+)/{ITERS} \[", (OUT / "kerbl_train.log").read_text(errors="replace")[-4000:])
                if steps and int(steps[-1]) // 2500 > last:
                    it = int(steps[-1]); last = it // 2500
                    say(f"Kerbl iter {it}/{ITERS}, {(time.time() - start) / it * (ITERS - it) / 60:.0f} min left")
        finally:
            proc.kill()
    if proc.returncode or not retrained.is_file():
        raise RuntimeError("Kerbl training failed:\n" + (OUT / "kerbl_train.log").read_text(errors="replace")[-2500:])
    (OUT / "kerbl_trained.json").write_text(json.dumps({"minutes": (time.time() - start) / 60, "sha256": sha(retrained)}))

# ---------------------------------------------------------------- 4. fine-tuning worker: E10.02 code, adapted to one flight and this camera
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
tag = arm
sys.path.insert(0, cfg["repo"])
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from fused_ssim import fused_ssim
from lpipsPyTorch.modules.lpips import LPIPS
from utils.loss_utils import ssim
from utils.graphics_utils import getProjectionMatrix

DEV, W, H, ITERS, K = cfg["dev"], cfg["w"], cfg["h"], cfg["iters"], cfg["k"]
OUT, MODELS = Path(cfg["out"]), Path(cfg["models"])
poses = pd.read_csv(cfg["poses"])
TANX, TANY = np.tan(poses["fovx"].median() / 2), np.tan(poses["fovy"].median() / 2)
NEAR, PI = 0.2, float(np.pi)
LAMBDA, MIN_SR, CYCLE, K_CYCLE, WARMUP = 0.05, 1e-3, ITERS // 5, 30, 200
OURS, SEED = arm.startswith("ours"), int(arm == "ours_seed1")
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
gpu = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
VR, VC = gpu(np.concatenate(VR)), gpu(np.concatenate(VC))
TR, TC = gpu(R_ALL[is_train]), gpu(C_ALL[is_train])

def camera(k):
    m = np.eye(4); m[:3, :3] = R_ALL[k]; m[:3, 3] = T_ALL[k]
    fovx, fovy = float(poses["fovx"].iloc[k]), float(poses["fovy"].iloc[k])
    view = gpu(m).transpose(0, 1)
    proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
    return SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H,
                           world_view_transform=view, full_proj_transform=view @ proj,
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
train_eval = np.flatnonzero(is_train)[::5]
rows = []
@torch.no_grad()
def evaluate(step, held_out):
    """Held-out views are scored only for the frozen Kerbl model and after the last iteration."""
    for k in [*(np.flatnonzero(~is_train) if held_out else []), *train_eval]:
        img, ref = render(CAMS[k], model, pipe, BG)["render"], gt(k)
        rows.append({"arm": arm, "step": step, "image": poses["image"].iloc[k], "frame": poses["frame"].iloc[k],
                     "role": "train" if is_train[k] else "held_out", "PSNR": (-10 * torch.log10(torch.mean((img - ref) ** 2))).item(),
                     "SSIM": ssim(img, ref).item(), "LPIPS": lpips(img[None], ref[None]).item()})
        if held_out and not is_train[k] and (k - np.flatnonzero(~is_train)[0]) % 7 == 0:
            both = torch.cat([img.clamp(0, 1), ref], 2)
            Image.fromarray((both * 255).byte().permute(1, 2, 0).cpu().numpy()).save(OUT / f"{'kerbl' if step < 0 else arm}_{poses['frame'].iloc[k]}.jpg", quality=90)
    d = pd.DataFrame(rows); d.to_csv(OUT / f"{tag}_per_view.csv", index=False)
    m = d[d["step"] == step].groupby("role")["PSNR"].mean()
    say(f"step {step}: " + ", ".join(f"{r} {v:.3f} dB" for r, v in m.items()))
    return m.get("held_out")

say(f"{len(TC)} training cameras, {len(VC)} virtual cameras on the flight paths")
if arm == "ours":
    start = evaluate(-1, True)                             # frozen Kerbl 30K, same metric code
    if cfg["kerbl_psnr"] and abs(start - cfg["kerbl_psnr"]) > 0.05:
        raise RuntimeError(f"Kerbl PSNR {start:.4f} does not match C2.02 ({cfg['kerbl_psnr']})")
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
    cols = [model._xyz, torch.zeros_like(model._xyz), model._features_dc.transpose(1, 2).flatten(1),
            model._features_rest.transpose(1, 2).flatten(1), model._opacity, model._scaling, model._rotation]
    table = np.ascontiguousarray(torch.cat([c.detach().cpu() for c in cols], 1).numpy().astype("<f4"))
    names = [(n, "<f4") for n in model.construct_list_of_attributes()]
    assert len(names) == table.shape[1]
    ply = MODELS / arm / f"iteration_{30000 + ITERS}" / "point_cloud.ply"
    ply.parent.mkdir(parents=True, exist_ok=True)
    if arm == "ours":
        PlyData([PlyElement.describe(table.view(names).reshape(-1), "vertex")]).write(str(ply))
    alpha = model.get_opacity[:, 0]
    info = {"arm": arm, "gaussians": len(alpha), "alpha_below_0.005": int((alpha < 0.005).sum()),
            "train_minutes": train_min, "peak_GB": torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else 0,
            "lambda": LAMBDA, "min_sr": MIN_SR, "virtual_cameras": len(VC), "removed": int(sum(len(r) for r in removed))}
(OUT / f"{tag}_done.json").write_text(json.dumps(info, indent=2))
say("ARM DONE")
'''
worker, cfg_file = TMP / "e11_01_worker.py", TMP / "cfg.json"
worker.write_text(WORKER, encoding="utf-8"); shutil.copy(worker, OUT)
cfg_file.write_text(json.dumps({"repo": str(REPO), "ply": str(kerbl), "poses": str(TMP / "poses.csv"), "gt": str(gt_file), "out": str(OUT),
                                "models": str(MODELS), "dev": DEV, "w": W, "h": H, "iters": FT_ITERS, "k": K,
                                "kerbl_psnr": KERBL_PSNR if found else None}))
gpus = list(range(max(1, torch.cuda.device_count())))
todo = [a for a in ARMS if not (OUT / f"{a}_done.json").is_file()]
say(f"{len(gpus)} GPU(s); arms to run: {todo}")
running, failed, shown = {}, [], {}
try:
    while todo or running:
        for g in gpus:
            if g not in running and todo:
                a = todo.pop(0); log = open(OUT / f"{a}.log", "w")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
                running[g] = (a, subprocess.Popen([sys.executable, str(worker), str(cfg_file), a], stdout=log, stderr=subprocess.STDOUT, env=env), log)
        time.sleep(5)
        for g, (a, proc, log) in list(running.items()):
            code = proc.poll()
            lines = (OUT / f"{a}.log").read_text(errors="replace").splitlines()
            for line in lines[shown.get(a, 0):]:
                if "| step" in line or "removed" in line or "virtual" in line or "DONE" in line:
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

# ---------------------------------------------------------------- 5. verdict
d = pd.concat([pd.read_csv(OUT / f"{a}_per_view.csv") for a in ARMS])
info = [json.loads((OUT / f"{a}_done.json").read_text()) for a in ARMS]
def views(arm, role):
    arm, step = ("ours", -1) if arm == "kerbl" else (arm, FT_ITERS)
    return d[(d["arm"] == arm) & (d["step"] == step) & (d["role"] == role)].set_index("image").sort_index()
table = pd.DataFrame([{"arm": a, "views": r, **views(a, r)[["PSNR", "SSIM", "LPIPS"]].mean(), "worst_PSNR": views(a, r)["PSNR"].min(),
                       "below_18dB": int((views(a, r)["PSNR"] < 18).sum()), "n": len(views(a, r))}
                      for r in ("held_out", "train") for a in ["kerbl", *ARMS]])
rng, rows = np.random.default_rng(0), []
for r in ("held_out", "train"):
    for a, b in [("ours", "kerbl"), ("ours_seed1", "kerbl"), ("ours", "kerbl_ft"), ("ours", "control")]:
        e = (views(a, r)["PSNR"] - views(b, r)["PSNR"]).to_numpy()
        boot = e[rng.integers(0, len(e), (5000, len(e)))].mean(1)
        rows.append({"views": r, "contrast": f"{a} - {b}", "mean": e.mean(), "img_lo": np.percentile(boot, 2.5), "img_hi": np.percentile(boot, 97.5),
                     "min": e.min(), "worse_0.1": int((e < -0.1).sum()), "n": len(e)})
contrasts = pd.DataFrame(rows)
def mean_of(role, name):
    return contrasts[(contrasts["views"] == role) & (contrasts["contrast"] == name)]["mean"].iloc[0]
checks = {"held-out: ours - kerbl >= -0.1 dB": bool(mean_of("held_out", "ours - kerbl") >= -MAX_DROP),
          "train: ours - kerbl >= -0.1 dB": bool(mean_of("train", "ours - kerbl") >= -MAX_TRAIN_DROP)}
verdict = "GO" if all(checks.values()) else "NO-GO"
table.to_csv(OUT / "E11_01_table.csv", index=False); contrasts.to_csv(OUT / "E11_01_contrasts.csv", index=False)
views("ours", "held_out").join(views("kerbl", "held_out"), rsuffix="_kerbl").to_csv(OUT / "E11_01_held_out_ours_vs_kerbl.csv")
summary = {"experiment": "E11.01 locked recipe on CharmLH", "verdict": verdict, "checks": checks, "arms": info, "kerbl_reused": bool(found),
           "note": "Held-out views are one block of 22 neighbouring frames, so the image interval is too narrow. Kerbl was scored on them before (C2.02)."}
(OUT / "E11_01_summary.json").write_text(json.dumps(summary, indent=2))
archive = Path(shutil.make_archive(str(WORK / "CharmLH_E11_01_results"), "zip", OUT))
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("\nCharmLH\n" + table.round(3).to_string(index=False))
print("\n" + contrasts.round(3).to_string(index=False))
print("\n" + pd.DataFrame(info)[["arm", "gaussians", "removed", "virtual_cameras", "train_minutes", "peak_GB"]].round(1).to_string(index=False))
print("\nChecks:", checks)
print("VERDICT:", verdict)
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB")
print("MODELS:", MODELS)
say("E11.01 CELL DONE")
