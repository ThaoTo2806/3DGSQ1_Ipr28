# Cell E14.03 — WHY DO HELD-OUT VIEWS HAVE THE WRONG BRIGHTNESS? Diagnosis only, no training, nothing to claim from it
# One GPU is enough | validation images only, test images never opened | no setting to change
# Input: 4px-zeit-e14-01-mcmc-models (and 4px-zeit-images). New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On.
#
# At 110 m the photos show a darker ground than the 3DGS-MCMC render, while the sky agrees. Two explanations:
#   A. each video has its own exposure (known problem, known remedies)      -> one level per video explains it, ground and sky change together
#   B. the sunlight changed during the flight                               -> the ground changes inside a video, the sky does not follow
# Measured without any model: brightness of the same SfM point in images that see it from nearly the same direction.
# Rule fixed before the run: a method built on this is tried only if (1) correcting the ground brightness of the val views, with the photo known,
#   gives at least 0.5 dB, and (2) interpolation over flight time from training images predicts at least half of the variation of the val images,
#   and (3) it explains at least 0.2 more of that variation (R2) than one constant level per video, which is only an exposure correction.
import hashlib, io, json, os, re, shutil, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
WORK, INPUT, TMP, DATA = Path("/kaggle/working"), Path("/kaggle/input"), Path("/tmp/e9_01"), Path("/tmp/e14_03")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / "3dgs_research/4px_zeit/E14/E14_03_brightness"
for p in (OUT, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H = "cuda", 1600, 900
ROUNDS, MAX_ANGLE, MIN_PAIR = 10, 10.0, 30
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
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, diff_gaussian_rasterization"], check=True)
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
# Vertical direction: normal of the horizontal flight levels, training cameras only, oriented upwards (450 m above 55 m)
flat_ = np.concatenate([C[~val & (group == g)] - C[~val & (group == g)].mean(0) for g in GROUPS])
up = np.linalg.eigh(flat_.T @ flat_)[1][:, 0]
up *= np.sign((C[group == "450m"].mean(0) - C[group == "55m"].mean(0)) @ up)
CX, CY = W / 2 * (1 + PP[0]), H / 2 * (1 + PP[1])
GT = np.load(gt_file, mmap_mode="r")

# ---------------------------------------------------------------- 3. brightness of the same surface point in different images (no model)
say("reading the SfM observations of the train and val images")
ids = {int(i): k for k, i in enumerate(poses["image_id"])}
obs_k, obs_xy, obs_p = [], [], []
with zipfile.ZipFile(data_zip) as z:
    member = {m.lower().replace("\\", "/"): m for m in z.namelist()}
    with z.open(member["sparse/images.txt"]) as f:
        lines = (l for l in f if not l.lstrip(b"\xef\xbb\xbf").startswith(b"#"))
        for head in lines:
            body = next(lines, b"")
            if not head.strip():
                raise RuntimeError("Unexpected layout of images.txt")
            k = ids.get(int(head.split(None, 1)[0]))
            if k is None:                                      # test, buffer and excluded images are skipped
                continue
            a = np.array(body.split(), dtype=np.float64).reshape(-1, 3)
            a = a[a[:, 2] >= 0]
            obs_k.append(np.full(len(a), k, np.int32)); obs_xy.append(a[:, :2] * W / 3840); obs_p.append(a[:, 2].astype(np.int64))
if len(obs_k) != N or sum(map(len, obs_p)) < 100 * N:
    raise RuntimeError(f"Observations of {len(obs_k)} images, expected {N}")
def brightness(k):
    """Mean of a 5x5 window around each observation, log of the 0-255 value; dark and saturated windows are dropped."""
    img = np.asarray(GT[k]).mean(2, dtype=np.float32)
    x, y = (np.clip(obs_xy[k][:, i].astype(int), 2, n - 3) for i, n in ((0, W), (1, H)))
    v = sum(img[y + dy, x + dx] for dy in range(-2, 3) for dx in range(-2, 3)) / 25
    return np.where((v > 12) & (v < 243), np.log(np.maximum(v, 1)), np.nan).astype(np.float32)
order_ = [int(a[0]) if len(a) else -1 for a in obs_k]
if order_ != list(range(N)):                                   # put the lists in the order of the pose table
    pos = {k: i for i, k in enumerate(order_)}
    obs_k, obs_xy, obs_p = ([L[pos[k]] for k in range(N)] for L in (obs_k, obs_xy, obs_p))
with ThreadPoolExecutor(4) as pool:
    logv = np.concatenate(list(pool.map(brightness, range(N))))
K_, XY, PT = np.concatenate(obs_k), np.concatenate(obs_xy), np.concatenate(obs_p)
ok = np.isfinite(logv); K_, XY, PT, logv = K_[ok], XY[ok], PT[ok], logv[ok]
ray = np.einsum("nji,nj->ni", R[K_], np.c_[(XY[:, 0] - CX) / FX, (XY[:, 1] - CY) / FX, np.ones(len(XY))])
ray = (ray / np.linalg.norm(ray, axis=1, keepdims=True)).astype(np.float32)
rng, parts = np.random.default_rng(0), []
for _ in range(ROUNDS):                                        # random pairs of observations of the same point, seen from nearly the same direction
    o = np.lexsort((rng.random(len(PT)), PT))
    a, b = o[:-1], o[1:]
    m = PT[a] == PT[b]; a, b = a[m], b[m]
    m = ((ray[a] * ray[b]).sum(1) > np.cos(np.deg2rad(MAX_ANGLE))) & (K_[a] != K_[b]); a, b = a[m], b[m]
    s = K_[a] > K_[b]; a, b = np.where(s, b, a), np.where(s, a, b)
    parts.append(pd.DataFrame({"i": K_[a], "j": K_[b], "d": logv[a] - logv[b]}))
pairs = pd.concat(parts).groupby(["i", "j"])["d"].agg(["median", "size"]).reset_index()
pairs = pairs[pairs["size"] >= MIN_PAIR]
say(f"{len(K_):,} observations, {len(pairs):,} image pairs with at least {MIN_PAIR} common points within {MAX_ANGLE} degrees")

def solve(p, free, fixed):
    """Brightness level of each image from pairwise differences: robust weighted least squares."""
    x = np.where(np.isfinite(fixed), fixed, 0.0); idx = np.full(N, -1); idx[free] = np.arange(len(free))
    i, j, d, w0 = p["i"].to_numpy(), p["j"].to_numpy(), p["median"].to_numpy(float), np.minimum(p["size"].to_numpy(float), 500)
    for _ in range(15):
        w = w0 / np.maximum(1, np.abs(d - x[i] + x[j]) / 0.02)
        A, b = np.zeros((len(free), len(free))), np.zeros(len(free))
        for s, u, v in ((1, i, j), (-1, j, i)):
            m = idx[u] >= 0
            np.add.at(A, (idx[u[m]], idx[u[m]]), w[m]); np.add.at(b, idx[u[m]], w[m] * s * d[m])
            q = m & (idx[v] >= 0); np.add.at(A, (idx[u[q]], idx[v[q]]), -w[q])
            q = m & (idx[v] < 0); np.add.at(b, idx[u[q]], w[q] * x[v[q]])
        x[free] = np.linalg.lstsq(A + 1e-6 * np.eye(len(A)), b, rcond=None)[0]
    return x
tr, va = np.flatnonzero(~val), np.flatnonzero(val)
i, j = pairs["i"].to_numpy(), pairs["j"].to_numpy()
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
both = pairs[~val[i] & ~val[j]]
n_part, part = connected_components(sp.coo_matrix((np.ones(len(both)), (both["i"], both["j"])), shape=(N, N)), directed=False)
main = np.bincount(part[tr]).argmax()
say(f"training images linked together: {(part[tr] == main).sum()} of {len(tr)}")
tr_ok = tr[part[tr] == main]
both = both[(part[both["i"]] == main) & (part[both["j"]] == main)]
lv = solve(both, tr_ok, np.full(N, np.nan))                    # training images only
lv[tr_ok] -= lv[tr_ok].mean(); lv[np.setdiff1d(tr, tr_ok)] = np.nan
known = np.isfinite(lv) & ~val
rest = pairs[(val[i] | known[i]) & (val[j] | known[j]) & (val[i] | val[j])]
level_ = solve(rest, va, np.where(known, lv, np.nan)); level_[~val & ~known] = np.nan           # val images: for checking only
linked = np.isin(va, np.r_[rest["i"], rest["j"]]); level_[va[~linked]] = np.nan
pred = np.full(N, np.nan)                                      # val level interpolated over flight time from the training images around the gap
for k in va:
    s = np.flatnonzero(known & (group == group[k])); s = s[np.argsort(frame[s])]
    x, y = frame[s].astype(float), level_[s]
    l, r_ = np.flatnonzero(x < frame[k])[-3:], np.flatnonzero(x > frame[k])[:3]
    if len(l) and len(r_):
        t = (frame[k] - x[l].mean()) / (x[r_].mean() - x[l].mean()); pred[k] = (1 - t) * y[l].mean() + t * y[r_].mean()

# ---------------------------------------------------------------- 4. renders of the two 3DGS-MCMC models
sys.path.insert(0, str(REPO))
from types import SimpleNamespace
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.graphics_utils import focal2fov, getProjectionMatrix
fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
proj[2, 0] += PP[0]; proj[2, 1] += PP[1]                       # principal point of SfM
gpu = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)
pipe, bg = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False), torch.zeros(3, device=DEV)
yy, xx = torch.meshgrid(torch.arange(H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5, indexing="ij")
local = torch.stack([(xx - CX) / FX, (yy - CY) / FX, torch.ones_like(xx)], -1); local = local / local.norm(dim=-1, keepdim=True)
psnr = lambda a, b: (-10 * torch.log10(((a - b) ** 2).mean())).item()
rows, small = [], {"gt": np.zeros((N, 90, 160, 3), np.uint8)}
def shrink(t):
    return (torch.nn.functional.adaptive_avg_pool2d(t[None], (90, 160))[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
for m in METHODS:
    model = GaussianModel(3); model.load_ply(str(BASE[m])); small[m] = np.zeros((N, 90, 160, 3), np.uint8)
    with torch.no_grad():
        for k in range(N):
            M = np.eye(4); M[:3, :3], M[:3, 3] = R[k], T[k]
            view = gpu(M).transpose(0, 1)
            cam = SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view,
                                  full_proj_transform=view @ proj, camera_center=gpu(C[k]), image_name=poses["image"].iloc[k])
            img = render(cam, model, pipe, bg)["render"].clamp(0, 1)
            ref = torch.from_numpy(np.array(GT[k])).to(DEV).permute(2, 0, 1).float() / 255
            above = (local @ gpu(R[k] @ up)) > 0.02          # pixels looking above the horizon: mostly sky
            gain = lambda q: (img[:, q] * ref[:, q]).sum(1) / (img[:, q] ** 2).sum(1).clamp_min(1e-9) if int(q.sum()) > 5000 else torch.ones(3, device=DEV)
            g_all, g_up, g_down = gain(torch.ones_like(above)), gain(above), gain(~above)
            down = torch.where(above, img, img * g_down[:, None, None])
            two = torch.where(above, img * g_up[:, None, None], down)
            rows.append({"model": m, "image": poses["image"].iloc[k], "group": group[k], "frame": frame[k], "split": poses["split"].iloc[k],
                         "PSNR": psnr(img, ref), "PSNR_one_gain": psnr(img * g_all[:, None, None], ref), "PSNR_ground_gain": psnr(down, ref), "PSNR_two_gains": psnr(two, ref),
                         "log_gain_all": g_all.log().mean().item(), "log_gain_sky": g_up.log().mean().item() if int(above.sum()) > 5000 else np.nan,
                         "log_gain_ground": g_down.log().mean().item(), "sky_share": above.float().mean().item()})
            small[m][k] = shrink(img)
            if m == METHODS[0]:
                small["gt"][k] = shrink(ref)
    del model
    v = pd.DataFrame(rows).query("model == @m and split == 'val'")["PSNR"].mean()
    if abs(v - BASE_PSNR[m]) > 0.05:
        raise RuntimeError(f"{m} scores {v:.3f} dB here, {BASE_PSNR[m]} dB in E14.01")
    say(f"{m}: {N} views rendered, val {v:.3f} dB as in E14.01")
d = pd.DataFrame(rows)

# Sky brightness: same world direction in different images (model-free); cells of 6 x 6 degrees between 3 and 40 degrees above the horizon
e1 = np.linalg.svd(up[None])[2][1]; e2_ = np.cross(up, e1)
gx, gy = np.meshgrid((np.arange(160) + 0.5) * W / 160, (np.arange(90) + 0.5) * H / 90)
loc = np.stack([(gx - CX) / FX, (gy - CY) / FX, np.ones_like(gx)], -1); loc /= np.linalg.norm(loc, axis=-1, keepdims=True)
sky = []
for k in range(N):
    D = loc @ R[k]
    el, az = np.degrees(np.arcsin(np.clip(D @ up, -1, 1))), np.degrees(np.arctan2(D @ e2_, D @ e1))
    q = (el > 3) & (el < 40)
    c = (np.floor((az[q] + 180) / 6) * 100 + np.floor(el[q] / 6)).astype(int)
    s = pd.Series(np.log(np.maximum(small["gt"][k].mean(2)[q], 1))).groupby(c).agg(["mean", "size"])
    s = s[s["size"] >= 20]; sky.append(pd.DataFrame({"k": k, "c": s.index, "v": s["mean"].to_numpy()}))
sky = pd.concat(sky)
t = sky.merge(sky, on="c"); t = t[t["k_x"] < t["k_y"]]; t["d"] = t["v_x"] - t["v_y"]
sp_ = t.groupby(["k_x", "k_y"])["d"].agg(["median", "size"]).reset_index().rename(columns={"k_x": "i", "k_y": "j"})
sp_ = sp_[sp_["size"] >= 4]
seen = np.unique(sp_[["i", "j"]].to_numpy())
sky_level = np.full(N, np.nan)
if len(seen) > 1:
    s = solve(sp_, seen, np.full(N, np.nan)); sky_level[seen] = s[seen] - s[seen].mean()

# ---------------------------------------------------------------- 5. tables and the rule
out = poses[["image", "group", "frame", "split"]].assign(ground_level=level_, predicted_level=pred, sky_level=sky_level)
out.to_csv(OUT / "levels.csv", index=False); d.to_csv(OUT / "render_gains.csv", index=False); pairs.to_csv(OUT / "ground_pairs.csv", index=False)
np.savez_compressed(OUT / "small_images.npz", **small)
a = out.groupby("group").agg(ground_mean=("ground_level", "mean"), ground_sd=("ground_level", "std"), sky_mean=("sky_level", "mean"), sky_sd=("sky_level", "std")).reindex(GROUPS)
a["largest_step"] = [out[out["group"] == g].sort_values("frame")["ground_level"].diff().abs().max() for g in GROUPS]
v = d[d["split"] == "val"].groupby(["group", "image"]).mean(numeric_only=True).reset_index()
b = v.groupby("group")[["PSNR", "PSNR_one_gain", "PSNR_ground_gain", "PSNR_two_gains", "log_gain_sky", "log_gain_ground"]].mean().reindex(GROUPS)
w = out[(out["split"] == "val")].dropna(subset=["ground_level", "predicted_level"])
flat = out[out["split"] == "train"]["ground_level"].mean()
err = lambda x: float(((w["ground_level"] - x) ** 2).mean())
r2 = 1 - err(w["predicted_level"]) / max(err(flat), 1e-12)
offs = out[out["split"] == "train"].groupby("group")["ground_level"].mean()
r2_video = 1 - err(w["group"].map(offs)) / max(err(flat), 1e-12)
gain_db = {c: float(v[c].mean() - v["PSNR"].mean()) for c in ("PSNR_one_gain", "PSNR_ground_gain", "PSNR_two_gains")}
x = out.dropna(subset=["ground_level", "sky_level"])
within = x[["ground_level", "sky_level"]] - x.groupby("group")[["ground_level", "sky_level"]].transform("mean")
report = {"experiment": "E14.03 brightness over flight time", "up_vector": up.tolist(), "val_views_checked": len(w), "R2_interpolated_over_time": r2, "R2_one_level_per_video": r2_video,
          "oracle_gain_dB": gain_db, "ground_sky_correlation_within_video": float(within.corr().iloc[0, 1]), "pp_ndc": PP, "test_images_opened": 0,
          "rule": "GO only if the ground gain of the oracle is at least 0.5 dB and R2 of the time interpolation is at least 0.5 and at least 0.2 above R2 of one level per video"}
report["GO"] = bool(gain_db["PSNR_ground_gain"] >= 0.5 and r2 >= 0.5 and r2 - r2_video >= 0.2)
(OUT / "E14_03_summary.json").write_text(json.dumps(report, indent=2))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nBrightness of the same surfaces and of the same sky directions, per video (natural log; 0.10 is about 10%)\n" + a.round(3).to_string())
print("\nVal views, mean of two 3DGS-MCMC models: PSNR after the best possible gain (uses the photo, upper bound only)\n" + b.round(3).to_string())
print("\nGround level of val images: measured, and predicted from training images only\n" + w.groupby(["group"])[["ground_level", "predicted_level"]].agg(["mean", "min", "max"]).reindex(GROUPS).round(3).to_string())
print("\n" + json.dumps(report, indent=2))
archive = Path(shutil.make_archive(str(WORK / "4px_zeit_E14_03_results"), "zip", OUT))
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
say("E14.03 CELL DONE")
