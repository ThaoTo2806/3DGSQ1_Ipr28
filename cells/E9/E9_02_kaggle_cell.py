# Cell E9.02 — WHY DOES THE HAZE COME BACK? (diagnostic, no training)
# Input: the E9.01 models (same session, or uploaded as a Kaggle Dataset) + 4px-zeit-e0-e1-models. GPU T4. Internet: On.
# Validation only; test images never opened. Exploratory: it does not change the E9.01 verdict.
#
# Q1  Do a few large Gaussians cause the haze again?          -> delete by val-pose solid angle (reference only)
# Q2  Does the flight-path score still find them?             -> re-prune with excess / corridor
# Q3  How did they appear: opacity, size or position change?  -> compare with the 30K model
import hashlib, io, json, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / "3dgs_research/4px_zeit/E9/E9_02_haze"
OUT.mkdir(parents=True, exist_ok=True)
DEV, W, H, K0 = "cuda", 1600, 900, 1000
FX = 0.853690 * W
TANX, TANY, NEAR = W / (2 * FX), H / (2 * FX), 0.2
GROUPS = ["55m", "110m", "160m", "200m", "257m", "350m", "450m"]
KS = [30, 100, 300, 1000]
ARMS = {"ours_prune": ["excess", "corridor"], "ours_full": ["excess", "corridor"], "control_prune": ["train_views"]}
END_PSNR = {"ours_prune": 24.230, "ours_full": 24.405, "control_prune": 22.547}   # E9.01
# Fixed before the run: re-pruning "works" if some K <= 300 brings 257 m to >= 25 dB and costs <= 0.30 dB on train views.
GO_257, MAX_TRAIN_DROP, MAX_K = 25.0, 0.30, 300

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def say(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)

# ---------------------------------------------------------------- 1. inputs
if DEV == "cuda":
    if not torch.cuda.is_available():
        raise RuntimeError("Enable the GPU T4 accelerator.")
    if torch.cuda.mem_get_info(0)[0] < 8 * 2**30:
        raise RuntimeError("GPU 0 is not free. Restart the kernel (files are kept), then run only this cell.")
if not (REPO / "gaussian_renderer/__init__.py").is_file():
    raise RuntimeError("Run R0.01, R0.02b, R0.03b and R0.03 first.")
def find_ply(test, what):
    for root in (WORK, INPUT):
        hits = [p for p in root.rglob("point_cloud.ply") if test(p)]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise RuntimeError(f"Several files match {what}: {hits}")
    raise RuntimeError(f"Missing {what}. Attach the E9.01 models Dataset and 4px-zeit-e0-e1-models.")
PLY = {a: find_ply(lambda p: a in p.parts and "iteration_35000" in p.parts, a) for a in ARMS}
PLY["kerbl"] = find_ply(lambda p: "iteration_30000" in p.parts and "4px" in str(p).lower(), "Kerbl 30K")
sys.path.insert(0, str(REPO))
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.graphics_utils import focal2fov, getProjectionMatrix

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

# ---------------------------------------------------------------- 2. cameras and images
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
val_idx = np.flatnonzero(~is_train)
eval_idx = np.concatenate([val_idx, np.flatnonzero(is_train)[::9]])
nv = len(val_idx)
val_group = poses["group"].to_numpy()[val_idx]
CAMS, GT = {k: camera(k) for k in eval_idx}, {}
with zipfile.ZipFile(data_zip) as z:
    for k in eval_idx:
        im = Image.open(io.BytesIO(z.read("images/" + poses["image"].iloc[k]))).convert("RGB").resize((W, H))
        GT[k] = torch.from_numpy(np.array(im)).permute(2, 0, 1)
say(f"{nv} val + {len(eval_idx) - nv} train images ready")

# ---------------------------------------------------------------- 3. helpers
pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
BG = torch.zeros(3, device=DEV)

def load(name):
    m = GaussianModel(3)
    m.load_ply(str(PLY[name]))
    for a in ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation"):
        getattr(m, a).requires_grad_(False)
    return m

@torch.no_grad()
def evaluate(m, ids=None):
    saved = m._opacity.data.clone()
    if ids is not None:
        m._opacity.data[ids] = -30.0
    out = [(-10 * torch.log10(torch.mean((render(CAMS[k], m, pipe, BG)["render"]
                                          - GT[k].to(DEV).float() / 255) ** 2))).item() for k in eval_idx]
    m._opacity.data.copy_(saved)
    return np.array(out)

@torch.no_grad()
def solid_angles(model, Rs, Cs):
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

# ---------------------------------------------------------------- 4. the 30K model, to follow each Gaussian
base = load("kerbl")
with torch.no_grad():
    at = solid_angles(base, TR, TC)
    ap = solid_angles(base, VR, VC)
    alpha0 = base.get_opacity[:, 0].clone()
    removed = {"control_prune": torch.topk(at * alpha0, K0).indices}
    removed["ours_prune"] = removed["ours_full"] = torch.topk((ap - at).clamp_min(0) * alpha0, K0).indices
    START = {"xyz": base._xyz.data.clone(), "size": base.get_scaling.max(1).values.clone(), "alpha": alpha0}
N0 = len(alpha0)
del base, at, ap
say("30K model read")

# ---------------------------------------------------------------- 5. re-prune every fine-tuned model
rows, offenders, per_view = [], [], []
for arm, rankings in ARMS.items():
    m = load(arm)
    keep = torch.ones(N0, dtype=torch.bool, device=DEV); keep[removed[arm]] = False
    if len(m._xyz) != int(keep.sum()):
        raise RuntimeError(f"{arm}: unexpected number of Gaussians")
    with torch.no_grad():
        alpha = m.get_opacity[:, 0]
        a_train, a_path = solid_angles(m, TR, TC), solid_angles(m, VR, VC)
        a_val = solid_angles(m, gpu(R_ALL[val_idx]), gpu(C_ALL[val_idx]))
        score = {"excess": alpha * (a_path - a_train).clamp_min(0), "corridor": alpha * a_path,
                 "train_views": alpha * a_train, "val_pose_ref": alpha * a_val}
    first = evaluate(m)
    if abs(first[:nv].mean() - END_PSNR[arm]) > 0.02:
        raise RuntimeError(f"{arm}: val {first[:nv].mean():.3f} does not match E9.01 ({END_PSNR[arm]})")
    for name, K in [("none", 0)] + [(r, K) for r in rankings + ["val_pose_ref"] for K in KS]:
        p = first if K == 0 else evaluate(m, torch.topk(score[name], K).indices)
        rows.append({"model": arm, "ranking": name, "K": K, "val": p[:nv].mean(), "d_train": (p - first)[nv:].mean(),
                     **{g: p[:nv][val_group == g].mean() for g in GROUPS}})
        per_view.append(pd.DataFrame({"model": arm, "ranking": name, "K": K, "image": poses["image"].iloc[eval_idx].to_numpy(),
                                      "split": poses["split"].iloc[eval_idx].to_numpy(), "PSNR": p}))
    # the 100 Gaussians that cover most of the 257 m validation views
    with torch.no_grad():
        sel = val_idx[val_group == "257m"]
        a257 = solid_angles(m, gpu(R_ALL[sel]), gpu(C_ALL[sel]))
        top = torch.topk(alpha * a257, 100).indices
        x0, s0, al0 = (START[k][keep][top] for k in ("xyz", "size", "alpha"))
        rank = {r: torch.argsort(torch.argsort(score[r], descending=True))[top] for r in ("excess", "corridor")}
        offenders.append(pd.DataFrame({
            "model": arm, "alpha": alpha[top].cpu(), "alpha_30K": al0.cpu(), "size": m.get_scaling.max(1).values[top].cpu(),
            "size_30K": s0.cpu(), "moved": (m._xyz[top] - x0).norm(dim=1).cpu(), "sr_257m_val": a257[top].cpu(),
            "sr_path": a_path[top].cpu(), "sr_train": a_train[top].cpu(),
            "dist_train_cam": torch.cdist(m._xyz[top], TC).min(1).values.cpu(),
            "excess_rank": rank["excess"].cpu(), "corridor_rank": rank["corridor"].cpu()}))
    del m, score
    say(f"{arm} done")

# ---------------------------------------------------------------- 6. report
table, off = pd.DataFrame(rows), pd.concat(offenders)
med = off.groupby("model", sort=False).median(numeric_only=True).T
off["hidden_by_train"] = off["sr_train"] >= off["sr_path"]            # excess is zero: the score cannot see it
off["excess_top1000"], off["corridor_top1000"] = off["excess_rank"] < 1000, off["corridor_rank"] < 1000
off["alpha_up"], off["size_up_10pct"] = off["alpha"] > off["alpha_30K"], off["size"] > 1.1 * off["size_30K"]
share = off.groupby("model", sort=False)[["hidden_by_train", "excess_top1000", "corridor_top1000", "alpha_up", "size_up_10pct"]].mean().T
def works(rankings, models):
    t = table[table["ranking"].isin(rankings) & table["model"].isin(models) & table["K"].between(1, MAX_K)]
    t = t[(t["257m"] >= GO_257) & (t["d_train"] >= -MAX_TRAIN_DROP)]
    return [f"{r.model}: {r.ranking}@{r.K}" for r in t.itertuples()]
ours = ["ours_prune", "ours_full"]
answer = {"excess": works(["excess"], ours), "corridor": works(["corridor"], ours),
          "control_train_views": works(["train_views"], ["control_prune"]), "val_pose_reference": works(["val_pose_ref"], ours)}
verdict = "RE-PRUNE WORKS" if answer["excess"] or answer["corridor"] else "RE-PRUNE NOT ENOUGH"

table.to_csv(OUT / "E9_02_table.csv", index=False)
off.to_csv(OUT / "E9_02_offenders_257m.csv", index=False)
pd.concat(per_view).to_csv(OUT / "E9_02_per_view.csv", index=False)
(OUT / "E9_02_summary.json").write_text(json.dumps({"experiment": "E9.02 haze diagnostic", "verdict": verdict, "works": answer,
    "rule": {"257m": GO_257, "max_train_drop": MAX_TRAIN_DROP, "max_K": MAX_K}, "test_images_opened": 0}, indent=2))
archive = Path(shutil.make_archive(str(WORK / "4px_zeit_E9_02_results"), "zip", OUT))
Path(str(archive) + ".sha256").write_text(f"{sha(archive)}  {archive.name}\n")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n" + table.round(3).to_string(index=False))
print("\nTop 100 Gaussians over the 257 m validation views, median\n" + med.round(4).to_string())
print("\nShare of those 100\n" + share.round(2).to_string())
print("\nSettings that pass the rule:", json.dumps(answer, indent=1))
print("VERDICT:", verdict)
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB")
say("E9.02 CELL DONE")
