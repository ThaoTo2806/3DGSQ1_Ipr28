# Cell E8.02 — FLIGHT-CORRIDOR PRUNING (one permanent mask, no per-view gate)
# Frozen Kerbl 30K | GPU T4 | no training | validation only | test images never opened
# Run after R0.01, R0.03b, R0.03. Input: 4px-zeit-e0-e1-models. Internet: On.
#
# Idea: air the drone flew through is empty. Virtual cameras are placed on the flight
# path interpolated from TRAINING poses only. Gaussians that cover a large solid angle
# from those cameras are removed once, for every view.
import gc, hashlib, io, json, math, re, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / "3dgs_research/4px_zeit/E8/E8_02_corridor"
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda"
W, H, FX = 1600, 900, 0.853690 * 1600
TANX, TANY, NEAR = W / (2 * FX), H / (2 * FX), 0.2
GROUPS = ["55m", "110m", "160m", "200m", "257m", "350m", "450m"]
KS = [300, 1000, 3000, 10000]
CORRIDOR, CONTROL = ["corridor", "excess"], ["train_views", "size_only"]
MAX_TRAIN_DROP = 0.10     # dB, fixed before the run
GO_PSNR, GO_MARGIN = 24.0, 0.30
CRGS_REF = 25.125568      # E7.14, same 75 views

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def say(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)

# ---------------------------------------------------------------- 1. inputs
if not torch.cuda.is_available():
    raise RuntimeError("Enable the GPU T4 accelerator.")
if not (REPO / "gaussian_renderer/__init__.py").is_file():
    raise RuntimeError("Run R0.01, R0.03b and R0.03 first.")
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
    def member(name):
        return io.BytesIO(z.read(next(m for m in z.namelist() if m.endswith("/" + name))))
    poses = pd.read_csv(member("E2_01a_train_val_poses.csv"))
    archived = (pd.read_csv(member("E2_04b_full_contributions.csv"), usecols=["image", "baseline_psnr"])
                .drop_duplicates("image").set_index("image")["baseline_psnr"])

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

# ---------------------------------------------------------------- 2. cameras
def q2r(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)

poses["split"] = poses["split"].astype(str).str.lower().replace({"validation": "val", "training": "train"})
if set(poses["split"]) != {"train", "val"}:
    raise RuntimeError("Pose table must hold train and val only")
poses["frame"] = poses["image"].str.extract(r"_(\d+)\.")[0].astype(int)
Q = poses[["qw", "qx", "qy", "qz"]].to_numpy(float)
R_ALL = q2r(Q)
T_ALL = poses[["tx", "ty", "tz"]].to_numpy(float)
C_ALL = -np.einsum("nji,nj->ni", R_ALL, T_ALL)
is_train = (poses["split"] == "train").to_numpy()
assert is_train.sum() == 519 and (~is_train).sum() == 75

def hermite(x, y, q):
    """Cubic Hermite interpolation. Across a gap the tangents come from the dense side."""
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

VR, VC, gap_rows = [], [], []
for g in GROUPS:
    sel = np.flatnonzero(is_train & (poses["group"] == g).to_numpy())
    sel = sel[np.argsort(poses["frame"].to_numpy()[sel])]
    x = poses["frame"].to_numpy(float)[sel]
    q = Q[sel].copy()
    for k in range(1, len(q)):
        if q[k] @ q[k-1] < 0:
            q[k] *= -1
    t = np.arange(x[0], x[-1] + 0.25, 0.5)
    vc = hermite(x, C_ALL[sel], t)
    VC.append(vc); VR.append(q2r(hermite(x, q, t)))
    val_c = C_ALL[(~is_train) & (poses["group"] == g).to_numpy()]   # report only, not used by the method
    gap_rows.append({"group": g, "virtual": len(t),
                     "val_to_path": np.median(np.linalg.norm(val_c[:, None] - vc[None], axis=2).min(1)),
                     "val_to_train": np.median(np.linalg.norm(val_c[:, None] - C_ALL[sel][None], axis=2).min(1))})
VC, VR = np.concatenate(VC), np.concatenate(VR)
paths = pd.DataFrame(gap_rows)
print(paths.round(3).to_string(index=False))

fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
PROJ = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)

def camera(k):
    m = np.eye(4); m[:3, :3] = R_ALL[k]; m[:3, 3] = T_ALL[k]
    view = torch.tensor(m, dtype=torch.float32, device=DEV).transpose(0, 1)
    return SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H,
                           world_view_transform=view, full_proj_transform=view @ PROJ,
                           camera_center=torch.tensor(C_ALL[k], dtype=torch.float32, device=DEV),
                           image_name=poses["image"].iloc[k])

# ---------------------------------------------------------------- 3. model and GT
plys = [p for p in INPUT.rglob("point_cloud.ply")
        if "iteration_30000" in p.parts and "4px" in str(p).lower()]
if len(plys) != 1:
    raise RuntimeError(f"Need exactly one 4px_zeit 30K PLY. Found: {plys}")
model = GaussianModel(3)
model.load_ply(str(plys[0]))
for name in ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation"):
    getattr(model, name).requires_grad_(False)
N = len(model._xyz)
assert N == 2619486
say(f"model loaded: {N:,} Gaussians")

val_idx = np.flatnonzero(~is_train)
train_idx = np.flatnonzero(is_train)[::9]          # 58 training views to measure damage
eval_idx = np.concatenate([val_idx, train_idx])
GT = {}
with zipfile.ZipFile(data_zip) as z:
    for k in eval_idx:
        im = Image.open(io.BytesIO(z.read("images/" + poses["image"].iloc[k]))).convert("RGB").resize((W, H))
        GT[k] = torch.from_numpy(np.array(im)).permute(2, 0, 1)
say(f"GT loaded: {len(val_idx)} val + {len(train_idx)} train")

pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
BG = torch.zeros(3, device=DEV)
CAMS = {k: camera(k) for k in eval_idx}
BASE_OPACITY = model._opacity.data.clone()

@torch.no_grad()
def evaluate(ids):
    model._opacity.data.copy_(BASE_OPACITY)
    if ids is not None:
        model._opacity.data[ids] = -30.0
    out = [(-10 * torch.log10(torch.mean((render(CAMS[k], model, pipe, BG)["render"]
                                          - GT[k].to(DEV).float() / 255) ** 2))).item() for k in eval_idx]
    model._opacity.data.copy_(BASE_OPACITY)
    return np.array(out)

nv = len(val_idx)
val_names = poses["image"].iloc[val_idx].to_numpy()
val_group = poses["group"].iloc[val_idx].to_numpy()
base = evaluate(None)
err = np.abs(base[:nv] - archived.loc[val_names].to_numpy())
print(f"Baseline val PSNR {base[:nv].mean():.4f} (archived 21.5750) | max per-view error {err.max():.4f} dB")
if err.max() > 0.05:
    raise RuntimeError("Baseline is not reproduced; stop here and send this output.")
say("baseline reproduced")

# ---------------------------------------------------------------- 4. solid-angle scores
with torch.no_grad():
    X, SC = model.get_xyz.data, model.get_scaling.data
    q = torch.nn.functional.normalize(model._rotation.data)
    w_, x_, y_, z_ = q.unbind(1)
    RG = torch.stack([1-2*(y_*y_+z_*z_), 2*(x_*y_-w_*z_), 2*(x_*z_+w_*y_),
                      2*(x_*y_+w_*z_), 1-2*(x_*x_+z_*z_), 2*(y_*z_-w_*x_),
                      2*(x_*z_-w_*y_), 2*(y_*z_+w_*x_), 1-2*(x_*x_+y_*y_)], 1).view(-1, 3, 3)
    WHITEN = RG.transpose(1, 2) / SC[:, :, None]          # S^-1 R^T
    VOL, SMAX = SC.prod(1), SC.max(1).values
    ALPHA = model.get_opacity.data[:, 0]

    def max_solid_angle(Rs, Cs):
        """Largest sigma-ellipsoid solid angle (up to pi) over cameras that see the Gaussian."""
        best = torch.zeros(N, device=DEV)
        for Rk, Ck in zip(torch.tensor(Rs, dtype=torch.float32, device=DEV),
                          torch.tensor(Cs, dtype=torch.float32, device=DEV)):
            d = X - Ck
            p = d @ Rk.T
            depth = p[:, 2]
            seen = ((depth > NEAR) & (p[:, 0].abs() <= TANX * depth + 3 * SMAX)
                    & (p[:, 1].abs() <= TANY * depth + 3 * SMAX))
            area = VOL * torch.bmm(WHITEN, d[:, :, None])[:, :, 0].norm(dim=1) / d.norm(dim=1).clamp_min(1e-6) ** 3
            best = torch.maximum(best, torch.where(seen, area, torch.zeros_like(area)))
        return best

    a_path = max_solid_angle(VR, VC)
    a_train = max_solid_angle(R_ALL[is_train], C_ALL[is_train])
    a_val = max_solid_angle(R_ALL[~is_train], C_ALL[~is_train])
    SCORES = {
        "corridor": ALPHA * a_path,                               # method A
        "excess": ALPHA * (a_path - a_train).clamp_min(0),        # method B: not supervised by any training view
        "train_views": ALPHA * a_train,                           # control: training cameras only
        "size_only": ALPHA * SMAX ** 2,                           # control: no camera at all
        "val_pose_ref": ALPHA * a_val,                            # reference only, not deployable
    }
    order = {k: torch.topk(s, max(KS)).indices for k, s in SCORES.items()}
del WHITEN, RG
gc.collect(); torch.cuda.empty_cache()
say(f"scores ready ({len(VC)} virtual cameras)")

# ---------------------------------------------------------------- 5. render every mask
psnr = {("kerbl", 0): base}
for name in SCORES:
    for K in KS:
        psnr[(name, K)] = evaluate(order[name][:K])
    say(f"rendered {name}")

rows = []
for (name, K), p in psnr.items():
    d = p - base
    rows.append({"ranking": name, "K": K, "val_PSNR": p[:nv].mean(), "d_val": d[:nv].mean(),
                 "d_train": d[nv:].mean(), "val_worse_0.1": int((d[:nv] < -0.1).sum()),
                 "worst_d_val": d[:nv].min(),
                 **{g: p[:nv][val_group == g].mean() for g in GROUPS}})
table = pd.DataFrame(rows)

# ---------------------------------------------------------------- 6. leave-one-altitude-out choice
def loao(family):
    """Choose (ranking, K) on six altitudes, apply it to the seventh."""
    allowed = [("kerbl", 0)] + [(n, K) for n in family for K in KS
                                if (psnr[(n, K)] - base)[nv:].mean() >= -MAX_TRAIN_DROP]
    out, chosen = np.zeros(nv), {}
    for g in GROUPS:
        held = val_group == g
        pick = max(allowed, key=lambda c: psnr[c][:nv][~held].mean())
        out[held], chosen[g] = psnr[pick][:nv][held], f"{pick[0]}@{pick[1]}"
    return out, chosen

ours, ours_pick = loao(CORRIDOR)
ctrl, ctrl_pick = loao(CONTROL)
rng = np.random.default_rng(0)
boot = (ours - ctrl)[rng.integers(0, nv, (5000, nv))].mean(1)
ci = [float(v) for v in np.percentile(boot, [2.5, 97.5])]
gain, margin = ours.mean() - base[:nv].mean(), ours.mean() - ctrl.mean()
if ours.mean() >= GO_PSNR and margin >= GO_MARGIN and ci[0] > 0:
    verdict = "GO"
elif gain >= 1.0:
    verdict = "PARTIAL"
else:
    verdict = "NO-GO"

# ---------------------------------------------------------------- 7. save
table.to_csv(OUT / "E8_02_table.csv", index=False)
paths.to_csv(OUT / "E8_02_paths.csv", index=False)
long = pd.concat([pd.DataFrame({"ranking": n, "K": K, "image": poses["image"].iloc[eval_idx].to_numpy(),
                                "split": ["val"] * nv + ["train"] * len(train_idx), "PSNR": p})
                  for (n, K), p in psnr.items()])
long.to_csv(OUT / "E8_02_per_view.csv", index=False)
np.savez_compressed(OUT / "E8_02_ids.npz", **{k: v.cpu().numpy() for k, v in order.items()})
deploy = table[table["ranking"].isin(CORRIDOR)].sort_values("val_PSNR").iloc[-1]
best = (deploy["ranking"], int(deploy["K"]))
with torch.no_grad():
    for g in ("200m", "257m"):
        k = val_idx[np.flatnonzero(val_group == g)[np.argmin(base[:nv][val_group == g])]]
        tiles = [GT[k].float() / 255, render(CAMS[k], model, pipe, BG)["render"].cpu()]
        model._opacity.data[order[best[0]][:best[1]]] = -30.0
        tiles.append(render(CAMS[k], model, pipe, BG)["render"].cpu())
        model._opacity.data.copy_(BASE_OPACITY)
        strip = (torch.cat(tiles, 2).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
        Image.fromarray(strip).resize((2400, 450)).save(OUT / f"E8_02_{g}_GT_Kerbl_Ours.jpg", quality=90)
summary = {"experiment": "E8.02 flight-corridor pruning", "verdict": verdict,
           "kerbl": float(base[:nv].mean()), "ours_LOAO": float(ours.mean()), "control_LOAO": float(ctrl.mean()),
           "crgs_reference": CRGS_REF, "margin_CI95": ci, "ours_choice": ours_pick, "control_choice": ctrl_pick,
           "rule": {"GO_PSNR": GO_PSNR, "GO_MARGIN": GO_MARGIN, "MAX_TRAIN_DROP": MAX_TRAIN_DROP, "K": KS},
           "virtual_cameras": len(VC), "test_images_opened": 0,
           "note": "Virtual cameras use training poses only. Validation views lie on the same flight path."}
(OUT / "E8_02_summary.json").write_text(json.dumps(summary, indent=2))
archive = Path(shutil.make_archive(str(WORK / "4px_zeit_E8_02_results"), "zip", OUT))
Path(str(archive) + ".sha256").write_text(f"{sha(archive)}  {archive.name}\n")

pd.set_option("display.width", 250)
print("\n" + table.round(3).to_string(index=False))
print("\nLOAO choice ours   :", ours_pick)
print("LOAO choice control:", ctrl_pick)
print(f"\nKerbl {base[:nv].mean():.3f} | control {ctrl.mean():.3f} | OURS {ours.mean():.3f} | CRGS ref {CRGS_REF:.3f} dB")
print(f"Ours - control: {margin:+.3f} dB, 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
print("VERDICT:", verdict)
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB")
say("E8.02 CELL DONE")
