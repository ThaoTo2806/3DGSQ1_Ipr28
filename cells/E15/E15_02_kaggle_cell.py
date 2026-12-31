# Cell E15.02 — DO GAUSSIANS HIDE CAMERA ERRORS OF THE TRAINING IMAGES? Diagnosis only, no training, nothing to claim from it
# One GPU is enough | validation images only, test images never opened | no setting to change
# Input: 4px-zeit-e14-01-mcmc-models (and 4px-zeit-images). New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On.
#
# On 7 local renders the photo and the 3DGS-MCMC render differ by a smooth sub-pixel shift, with the same radial shape at every altitude.
#   A. no model: SfM reprojection errors of the TRAINING images against the position in the image -> is a lens error left in the pinhole camera?
#   B. shift between render and photo, for all 75 val views and every 9th training view -> is the error visible only in views that were not trained on?
# Rules fixed before the run:
#   1. "lens error": the radial profile of A has a range of at least 0.15 px and correlates at least 0.7 with the profile of the val shifts of B
#      -> next step: calibrate the lens from the training images and retrain.
#   2. "hidden error": the shift measured with seed 0 and applied to seed 1 improves the val views by at least 0.3 dB (block interval above 0) and
#      the training views by less than half of that -> next step: calibration from views left out of training against the usual joint optimisation.
import hashlib, io, json, os, re, shutil, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
WORK, INPUT, TMP, DATA = Path("/kaggle/working"), Path("/kaggle/input"), Path("/tmp/e9_01"), Path("/tmp/e15_02")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / "3dgs_research/4px_zeit/E15/E15_02_camera"
for p in (OUT, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H = "cuda", 1600, 900
FX = 0.853690 * W
METHODS = ["mcmc_s0", "mcmc_s1"]
BASE_SHA = {"mcmc_s0": "bad57efd16822b16ff32be08001b44f7d518ec3d450c2a4825643961947025e8",
            "mcmc_s1": "3ee71a024c515ef16f913963d0a860853368f7548863ecdbfc278c92b9c0991d"}
BASE_PSNR = {"mcmc_s0": 27.364, "mcmc_s1": 27.158}   # E14.01; the check allows 0.05 dB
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
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, diff_gaussian_rasterization, cv2"], check=True)
if shutil.disk_usage(WORK).free < 5 * 2**30:
    raise RuntimeError(f"Need 5 GB free in {WORK}.")

BASE, files = {}, [p for root in (INPUT, *WORK.glob("4px_zeit_E*_models")) for p in root.rglob("point_cloud.ply") if "iteration_30000" in p.as_posix()]
for m in METHODS:
    files.sort(key=lambda p: f"/{m}/" not in p.as_posix())     # likely file first
    BASE[m] = next((p for p in files if sha(p) == BASE_SHA[m]), None)
    if BASE[m] is None:
        raise RuntimeError(f"{m} model not found. Add 4px-zeit-e14-01-mcmc-models as input.")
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

# ---------------------------------------------------------------- 2. geometry of the 594 train/val views
def q2r(q):
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
R, T = q2r(poses[["qw", "qx", "qy", "qz"]].to_numpy(float)), poses[["tx", "ty", "tz"]].to_numpy(float)
C = -np.einsum("nji,nj->ni", R, T)
val, group, frame = (poses["split"] == "val").to_numpy(), poses["group"].to_numpy(), poses["frame"].to_numpy()
N = len(poses)
CX, CY = W / 2 * (1 + PP[0]), H / 2 * (1 + PP[1])
GT = np.load(gt_file, mmap_mode="r")

RAD = np.arange(0, 950, 50); RC = (RAD[:-1] + RAD[1:]) / 2                       # radius bins in pixels at 1600x900
def outward(dx, dy, x, y):
    """Component of a shift that points away from the principal point, and the radius."""
    u, v = x - CX, y - CY; r_ = np.hypot(u, v)
    return (dx * u + dy * v) / np.maximum(r_, 1e-6), r_
def profile(value, radius):
    b = np.digitize(radius, RAD) - 1
    return np.array([np.nanmedian(value[b == i]) if np.isfinite(value[b == i]).sum() >= 50 else np.nan for i in range(len(RC))])

# ---------------------------------------------------------------- 3. A: reprojection errors of SfM, no Gaussian model
say("reading SfM points and observations")
ids = {int(i): k for k, i in enumerate(poses["image_id"])}
with zipfile.ZipFile(data_zip) as z:
    member = {m.lower().replace("\\", "/"): m for m in z.namelist()}
    pid, xyz = [], []
    with z.open(member["sparse/points3d.txt"]) as f:
        for l in f:
            c = l.split(None, 4)
            if len(c) >= 4 and not c[0].lstrip(b"\xef\xbb\xbf").startswith(b"#"):
                pid.append(int(c[0])); xyz.append((float(c[1]), float(c[2]), float(c[3])))
    pid, xyz = np.array(pid), np.array(xyz); o = np.argsort(pid); pid, xyz = pid[o], xyz[o]
    parts, seen = [], set()
    with z.open(member["sparse/images.txt"]) as f:
        lines = (l for l in f if not l.lstrip(b"\xef\xbb\xbf").startswith(b"#"))
        for head in lines:
            body = next(lines, b"")
            if not head.strip():
                raise RuntimeError("Unexpected layout of images.txt")
            k = ids.get(int(head.split(None, 1)[0]))
            if k is None:                                      # test, buffer and excluded images are skipped
                continue
            a = np.array(body.split(), dtype=np.float64).reshape(-1, 3); a = a[a[:, 2] >= 0]; seen.add(k)
            i = np.clip(np.searchsorted(pid, a[:, 2].astype(np.int64)), 0, len(pid) - 1); q = pid[i] == a[:, 2]
            X = xyz[i[q]] @ R[k].T + T[k]; xy = a[q, :2] * W / 3840; f_ = X[:, 2] > 0
            parts.append(pd.DataFrame({"k": k, "x": xy[f_, 0], "y": xy[f_, 1], "dx": xy[f_, 0] - (FX * X[f_, 0] / X[f_, 2] + CX), "dy": xy[f_, 1] - (FX * X[f_, 1] / X[f_, 2] + CY)}))
if len(seen) != N:
    raise RuntimeError(f"Observations of {len(seen)} images, expected {N}")
obs = pd.concat(parts, ignore_index=True); del parts
obs["out"], obs["r"] = outward(obs["dx"].to_numpy(), obs["dy"].to_numpy(), obs["x"].to_numpy(), obs["y"].to_numpy())
obs["train"] = ~val[obs["k"]]; obs["group"] = group[obs["k"]]
size = np.hypot(obs["dx"], obs["dy"])
say(f"{len(obs):,} observations; reprojection error median {size.median():.3f} px, 90% {size.quantile(.9):.3f} px at {W}x{H}")
if size.median() > 3:
    raise RuntimeError("Reprojection errors are too large: wrong camera convention?")
o = obs[obs["train"]]
sfm = {"all": profile(o["out"].to_numpy(), o["r"].to_numpy()), **{g: profile(s["out"].to_numpy(), s["r"].to_numpy()) for g, s in o.groupby("group")}}
cell = (o["y"] // 50).astype(int).clip(0, 17) * 32 + (o["x"] // 50).astype(int).clip(0, 31)
g_ = o.groupby(cell)[["dx", "dy"]].median(); sfm_map = np.full((18 * 32, 2), np.nan); sfm_map[g_.index] = g_.to_numpy(); sfm_map = sfm_map.reshape(18, 32, 2)
per_image = obs.groupby("k")[["dx", "dy", "out"]].median().reindex(range(N))

# ---------------------------------------------------------------- 4. renders of the two 3DGS-MCMC models and shift against the photo
sys.path.insert(0, str(REPO))
from types import SimpleNamespace
import cv2
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.graphics_utils import focal2fov, getProjectionMatrix
fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
proj[2, 0] += PP[0]; proj[2, 1] += PP[1]                       # principal point of SfM
gpu = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)
pipe, bg = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False), torch.zeros(3, device=DEV)
rows_ = np.r_[np.flatnonzero(val), np.flatnonzero(~val)[::9]]
images = {}
for m in METHODS:
    model = GaussianModel(3); model.load_ply(str(BASE[m]))
    images[m] = np.lib.format.open_memmap(DATA / f"{m}.npy", mode="w+", dtype=np.float16, shape=(len(rows_), H, W, 3))
    with torch.no_grad():
        for n, k in enumerate(rows_):
            M = np.eye(4); M[:3, :3], M[:3, 3] = R[k], T[k]
            view = gpu(M).transpose(0, 1)
            cam = SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view,
                                  full_proj_transform=view @ proj, camera_center=gpu(C[k]), image_name=poses["image"].iloc[k])
            images[m][n] = render(cam, model, pipe, bg)["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    del model
    say(f"{m}: {len(rows_)} views rendered")
psnr = lambda a, b: float(-10 * np.log10(((a - b) ** 2).mean()))
v = {m: np.mean([psnr(images[m][n].astype(np.float32), np.asarray(GT[k], np.float32) / 255) for n, k in enumerate(rows_) if val[k]]) for m in METHODS}
for m in METHODS:
    if abs(v[m] - BASE_PSNR[m]) > 0.05:
        raise RuntimeError(f"{m} scores {v[m]:.3f} dB here, {BASE_PSNR[m]} dB in E14.01")
say(f"val PSNR as in E14.01: {v}")

cv2.setNumThreads(1)
gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
def band(a):                                                   # detail only: independent of brightness errors
    a = a.mean(2); return np.clip((a - blur(a, 12)) * 400 + 128, 0, 255).astype(np.uint8)
def shift(ref, img):
    """Position in the render of each photo pixel (minus its own position); unreliable pixels are dropped."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a, b = band(ref), band(img); f, back = dis.calc(a, b, None), dis.calc(b, a, None)
    e = np.linalg.norm(f + cv2.remap(back, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR), axis=2)
    w = ((e < 0.5) & (np.linalg.norm(f, axis=2) < 4) & (blur(((a.astype(np.float32) - 128) / 400) ** 2, 6) > 2e-4)).astype(np.float32)
    return f, w
def smooth(f, w):
    return np.stack([blur(f[..., c] * w, 8) / np.maximum(blur(w, 8), 1e-3) for c in (0, 1)], -1)
def warp(img, f):
    return cv2.remap(img, gx + f[..., 0], gy + f[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
def job(n):
    k = rows_[n]; ref = np.asarray(GT[k], np.float32) / 255; img = [images[m][n].astype(np.float32) for m in METHODS]
    s = [shift(ref, a) for a in img]; f = [smooth(*q) for q in s]
    base = [psnr(a, ref) for a in img]
    cross = np.mean([psnr(warp(img[1], f[0]), ref) - base[1], psnr(warp(img[0], f[1]), ref) - base[0]])      # shift of one seed, image of the other
    flip = np.mean([psnr(warp(img[1], -f[0]), ref) - base[1], psnr(warp(img[0], -f[1]), ref) - base[0]])     # control: opposite direction
    both = (s[0][1] * s[1][1]) > 0; mean = (s[0][0] + s[1][0]) / 2
    common = np.sqrt(max(0.0, float((s[0][0][both] * s[1][0][both]).sum(-1).mean()))) if both.any() else np.nan   # part shared by both seeds, px
    small = np.stack([np.where(both, mean[..., c], np.nan)[5::10, 5::10] for c in (0, 1)], -1).astype(np.float32)
    return {"image": poses["image"].iloc[k], "group": group[k], "frame": frame[k], "split": "val" if val[k] else "train", "PSNR": np.mean(base), "gain_other_seed": cross,
            "gain_opposite": flip, "shift_px": float(np.median(np.linalg.norm(mean[both], axis=-1))) if both.any() else np.nan, "shared_shift_px": common, "valid": float(both.mean())}, small
with ThreadPoolExecutor(4) as pool:
    res = list(pool.map(job, range(len(rows_))))
d, flows = pd.DataFrame([r_[0] for r_ in res]), np.stack([r_[1] for r_ in res])
say("shifts measured")
x_, y_ = np.meshgrid(np.arange(5, W, 10), np.arange(5, H, 10))
is_val = val[rows_]; out_, rad_ = outward(flows[..., 0], flows[..., 1], x_ + 0.5, y_ + 0.5)
# The flow is "where the render has the photo's content"; its negative is photo minus render, the sign used in A
prof = lambda sel: profile(-out_[sel].ravel(), np.broadcast_to(rad_, out_[sel].shape).ravel())
gs = {"val": prof(is_val), "train": prof(~is_val), **{f"val {g}": prof(is_val & (group[rows_] == g)) for g in GROUPS}}

# ---------------------------------------------------------------- 5. tables and rules
def interval(s):
    """Block bootstrap: blocks of 10 consecutive views within a video."""
    s = s.sort_values(["group", "frame"]); b = s["group"] + "_" + (s.groupby("group").cumcount() // 10).astype(str)
    q = [a.to_numpy() for _, a in s["gain_other_seed"].groupby(b)]; rng = np.random.default_rng(0)
    r_ = [np.concatenate([q[i] for i in rng.integers(0, len(q), len(q))]).mean() for _ in range(5000)]
    return [float(s["gain_other_seed"].mean()), *map(float, np.percentile(r_, [2.5, 97.5]))]
dv, dt = d[d["split"] == "val"], d[d["split"] == "train"]
gv, gt_ = interval(dv), interval(dt)
ok = np.isfinite(sfm["all"]) & np.isfinite(gs["val"])
rho, span = float(np.corrcoef(sfm["all"][ok], gs["val"][ok])[0, 1]), float(np.nanmax(sfm["all"]) - np.nanmin(sfm["all"]))
report = {"experiment": "E15.02 camera errors hidden by the Gaussians", "views": {"val": len(dv), "train": len(dt)}, "reprojection_error_median_px": float(size.median()),
          "sfm_profile_range_px": span, "profile_correlation": rho, "gain_val_dB": gv, "gain_val_without_450m_dB": interval(dv[dv["group"] != "450m"]), "gain_train_dB": gt_,
          "rule_1_lens_error": bool(span >= 0.15 and rho >= 0.7), "rule_2_hidden_error": bool(gv[0] >= 0.3 and gv[1] > 0 and gt_[0] < gv[0] / 2), "pp_ndc": PP, "test_images_opened": 0}
(OUT / "E15_02_summary.json").write_text(json.dumps(report, indent=2))
d.to_csv(OUT / "shifts.csv", index=False)
P_ = pd.DataFrame({"radius": RC, "sfm train": sfm["all"], **{f"sfm {g}": sfm.get(g, np.full(len(RC), np.nan)) for g in GROUPS}, **{f"render {a}": b for a, b in gs.items()}})
P_.to_csv(OUT / "radial_profiles.csv", index=False)
poses[["image", "group", "frame", "split"]].join(per_image.reset_index(drop=True)).to_csv(OUT / "sfm_per_image.csv", index=False)
np.savez_compressed(OUT / "shift_fields.npz", flows=flows.astype(np.float16), rows=rows_, sfm_map=sfm_map.astype(np.float32))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nShift away from the image centre (px, photo minus model) by radius: SfM points of training images, and 3DGS-MCMC renders\n" +
      P_[["radius", "sfm train", "render val", "render train", *[f"render val {g}" for g in GROUPS]]].round(2).to_string(index=False))
print("\nShift between render and photo; gain when the shift of one seed corrects the render of the other seed\n" +
      d.groupby(["split", "group"])[["PSNR", "gain_other_seed", "gain_opposite", "shift_px", "shared_shift_px", "valid"]].mean().reindex(GROUPS, level=1).round(3).to_string())
print("\n" + json.dumps(report, indent=2))
archive = Path(shutil.make_archive(str(WORK / "4px_zeit_E15_02_results"), "zip", OUT))
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
say("E15.02 CELL DONE")
