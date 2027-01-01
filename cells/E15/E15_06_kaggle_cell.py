# Cell E15.06 — WHERE DOES THE GAP BETWEEN TRAINING AND VALIDATION VIEWS COME FROM? Diagnosis only, no training, nothing to claim from it
# One GPU is enough | validation images only, test images never opened | no setting to change
# Input: 4px-zeit-e15-04-affine-models (and 4px-zeit-images). New session: R0.01, R0.02b, R0.03b, R0.03, DATA.01 first. Internet: On.
#
# Best model so far: 3DGS-MCMC + one colour matrix per image (E15.04 affine), about 32.3 dB on training views and 28.7 dB on validation views.
# The squared error of each view, averaged over the two seeds, is split into four parts that add up exactly:
#   random    differs between seeds:  mean((render0 - render1)^2) / 2;  the rest is the error shared by both seeds, mean(error0 * error1)
#   colour    shared, constant over blocks of 100 x 100 px (brightness, tint, illumination)
#   geometry  shared, removed when the sub-pixel shift measured with one seed is applied to the other seed
#   detail    shared, what is left (missing or wrong detail)
# The same split on every 5th training view is the reference. The shift is measured against the photo itself, so "geometry" is an upper bound.
# Rule fixed before the run. For each part: PSNR gain on validation views if that part fell to its mean on training views of the same altitude.
#   A part is a target for a new method only if the gain is at least 0.5 dB, its block interval is above 0, and it is at least 0.3 dB without 110 m.
#   The next idea addresses the target with the largest gain. If no part passes, no new training is started on this basis.
import base64, hashlib, io, json, shutil, subprocess, sys, time, urllib.request, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
WORK, INPUT, DATA = Path("/kaggle/working"), Path("/kaggle/input"), Path("/tmp/e15_06")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / "3dgs_research/4px_zeit/E15/E15_06_gap"
for p in (OUT, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, B = "cuda", 1600, 900, 100
METHODS = ["affine_s0", "affine_s1"]
BASE_SHA = {"affine_s0": "d44f12d923609ecb890830fdcdc43b451c8050ade00600308b7b4408e2554038",
            "affine_s1": "2c4f74976001ce9c863c66927beb09e31067a0cd9a184118ef36ca6a88a98979"}
BASE_PSNR = {"affine_s0": 28.802, "affine_s1": 28.701}         # E15.04, on undistorted photos; the check allows 0.05 dB
LENS = {"k1": 0.00672664101134626, "f": 0.8536903027190873, "cx": 0.5017965875176339, "cy": 0.5014132197777333}      # E15.04
FX, PP = LENS["f"] * W, [2 * LENS["cx"] - 1, 2 * LENS["cy"] - 1]
GROUPS, PARTS = ["55m", "110m", "160m", "200m", "257m", "350m", "450m"], ["random", "colour", "geometry", "detail"]
# Learned 3x4 colour matrices of E15.04 (x 10000) for the views used here; a validation view has the matrix interpolated between its neighbours in flight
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
if DEV == "cuda" and torch.cuda.mem_get_info(0)[0] / 2**30 < 12:
    raise RuntimeError("GPU 0 has less than 12 GB free. Restart the kernel (files are kept), then run only this cell.")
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
ROWS = np.r_[np.flatnonzero(poses["split"] == "val"), np.flatnonzero(poses["split"] == "train")[::5]]
M_ = np.frombuffer(zlib.decompress(base64.b64decode(COLOUR)), "<i2").reshape(2, len(ROWS), 3, 4) / 1e4
colour = {m: {k: M_[i, n] for n, k in enumerate(ROWS)} for i, m in enumerate(METHODS)}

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

# ---------------------------------------------------------------- 2. renders of the two models
sys.path.insert(0, str(REPO))
from types import SimpleNamespace
import gaussian_renderer
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import focal2fov, getProjectionMatrix
RAW = {}
class Rasterizer(gaussian_renderer.GaussianRasterizer):        # the installed renderer clamps to [0, 1]; the colour matrix belongs before the clamp
    def forward(self, *a, **k):
        r = super().forward(*a, **k); RAW["image"] = r[0]; return r
gaussian_renderer.GaussianRasterizer = Rasterizer
fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
proj[2, 0] += PP[0]; proj[2, 1] += PP[1]                       # principal point of SfM
gpu = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)
pipe, bg = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False), torch.zeros(3, device=DEV)
psnr = lambda a, b: float(-10 * np.log10(((a - b) ** 2).mean()))
blocks = lambda a, s: a.reshape(H // s, s, W // s, s, -1).mean((1, 3))            # means over s x s px
images, depth20 = {}, np.zeros((len(ROWS), H // 20, W // 20), np.float32)
for m in METHODS:
    model = GaussianModel(3); model.load_ply(str(BASE[m])); model.active_sh_degree = 3
    images[m] = np.lib.format.open_memmap(DATA / f"{m}.npy", mode="w+", dtype=np.float16, shape=(len(ROWS), H, W, 3))
    with torch.no_grad():
        for n, k in enumerate(ROWS):
            p = poses.iloc[k]; q = np.array([p.qw, p.qx, p.qy, p.qz], float); w, x, y, z = q / np.linalg.norm(q); t = np.array([p.tx, p.ty, p.tz], float)
            R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
            M = np.eye(4); M[:3, :3], M[:3, 3] = R, t
            view = gpu(M).transpose(0, 1)
            cam = SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view,
                                  full_proj_transform=view @ proj, camera_center=gpu(-R.T @ t), image_name=p["image"])
            r = gaussian_renderer.render(cam, model, pipe, bg); C = gpu(colour[m][k])
            images[m][n] = (torch.einsum("ij,jhw->ihw", C[:, :3], RAW["image"]) + C[:, 3, None, None]).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            depth20[n] += blocks(r["depth"].reshape(H, W, 1).cpu().numpy(), 20)[..., 0] / 2
    del model
    say(f"{m}: {len(ROWS)} views rendered")
v = {m: float(np.mean([psnr(images[m][n].astype(np.float32), np.asarray(photo[n], np.float32) / 255) for n in np.flatnonzero(is_val)])) for m in METHODS}
for m in METHODS:
    if abs(v[m] - BASE_PSNR[m]) > 0.05:
        raise RuntimeError(f"{m} scores {v[m]:.3f} dB here, {BASE_PSNR[m]} dB in E15.04. Send this output.")
say(f"validation PSNR as in E15.04: {v}")

# ---------------------------------------------------------------- 3. split of the squared error
gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
def band(a):                                                   # detail only: independent of brightness errors
    a = a.mean(2); return np.clip((a - blur(a, 12)) * 400 + 128, 0, 255).astype(np.uint8)
def shift(ref, img):
    """Smooth position in the render of each photo pixel, minus its own position (method of E15.02)."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a, b = band(ref), band(img); f, back = dis.calc(a, b, None), dis.calc(b, a, None)
    e = np.linalg.norm(f + cv2.remap(back, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR), axis=2)
    w = ((e < 0.5) & (np.linalg.norm(f, axis=2) < 4) & (blur(((a.astype(np.float32) - 128) / 400) ** 2, 6) > 2e-4)).astype(np.float32)
    return np.stack([blur(f[..., c] * w, 8) / np.maximum(blur(w, 8), 1e-3) for c in (0, 1)], -1), w
warp = lambda img, f: cv2.remap(img, gx + f[..., 0], gy + f[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
def shared(a, b):
    """Error common to both seeds: total, and its part that is constant over blocks."""
    return float((a * b).mean(dtype=np.float64)), float((blocks(a, B) * blocks(b, B)).mean(dtype=np.float64))
def fit_colour(img, ref):
    """One 3x4 matrix per view, least squares against the photo."""
    X = np.c_[img[::4, ::4].reshape(-1, 3), np.ones(H // 4 * (W // 4))]; return np.linalg.lstsq(X, ref[::4, ::4].reshape(-1, 3), rcond=None)[0].T
paint = lambda C, img: (img @ C[:, :3].T + C[:, 3]).astype(np.float32)
def job(n):
    ref = np.asarray(photo[n], np.float32) / 255; img = [images[m][n].astype(np.float32) for m in METHODS]; err = [a - ref for a in img]
    s, c = shared(*err); random = float(((img[0] - img[1]) ** 2).mean(dtype=np.float64)) / 2
    (f0, w0), (f1, w1) = shift(ref, img[0]), shift(ref, img[1])
    moved, back = [warp(img[0], f1), warp(img[1], f0)], [warp(img[0], -f1), warp(img[1], -f0)]     # shift of the other seed; control: opposite direction
    s1, c1 = shared(moved[0] - ref, moved[1] - ref); s2, c2 = shared(back[0] - ref, back[1] - ref)
    r = {"MSE": float((err[0] ** 2).mean(dtype=np.float64) + (err[1] ** 2).mean(dtype=np.float64)) / 2, "PSNR": np.mean([psnr(a, ref) for a in img]),
         "random": random, "colour": c, "geometry": (s - c) - (s1 - c1), "detail": s1 - c1, "geometry_opposite": (s - c) - (s2 - c2),
         "random_colour": float(((blocks(img[0], B) - blocks(img[1], B)) ** 2).mean()) / 2}
    # what simple oracles would give, always measured on one seed and applied to the other
    C0, C1 = fit_colour(img[0], ref), fit_colour(img[1], ref); up = lambda e: cv2.resize(blocks(e, B), (W, H), interpolation=cv2.INTER_CUBIC)
    r["gain_matrix"] = np.mean([psnr(paint(C1, img[0]), ref), psnr(paint(C0, img[1]), ref)]) - r["PSNR"]
    r["gain_colour_map"] = np.mean([psnr(img[0] - up(err[1]), ref), psnr(img[1] - up(err[0]), ref)]) - r["PSNR"]
    r["gain_shift"] = np.mean([psnr(a, ref) for a in moved]) - r["PSNR"]
    r["gain_two_seed_mean"] = psnr((img[0] + img[1]) / 2, ref) - r["PSNR"]
    both = w0 * w1 > 0; r["shift_px"] = float(np.median(np.linalg.norm((f0 + f1)[both] / 2, axis=-1))) if both.any() else np.nan
    fine = lambda a: float((a.mean(2) - blur(a.mean(2), 2)).std()); r["fine_contrast_ratio"] = np.mean([fine(a) for a in img]) / fine(ref)      # below 1: render is blurred
    maps = np.concatenate([blocks(err[0], 20), blocks(err[1], 20), blocks(ref, 20)], -1).astype(np.float16)
    power = np.stack([blocks((err[0] * err[1]).mean(2, keepdims=True), 20)[..., 0], blocks(((img[0] - img[1]) ** 2).mean(2, keepdims=True), 20)[..., 0] / 2]).astype(np.float32)
    return r, maps, power
with ThreadPoolExecutor(4) as pool:
    res = list(pool.map(job, range(len(ROWS))))
d = pd.concat([info, pd.DataFrame([r[0] for r in res])], axis=1)
worst = float((d[PARTS].sum(axis=1) / d["MSE"] - 1).abs().max())
if worst > 1e-3:
    raise RuntimeError(f"The four parts do not add up (relative error {worst:.2e})")
say(f"errors split; the four parts add up to the total within {worst:.1e}")

# ---------------------------------------------------------------- 4. tables and rule
val, train = d[d["split"] == "val"].copy(), d[d["split"] == "train"]
level = train.groupby("group")[PARTS].mean()
for p in PARTS:
    val["potential_" + p] = -10 * np.log10((1 - (val[p] - val["group"].map(level[p])) / val["MSE"]).clip(lower=1e-3))
def interval(s, c):
    """Block bootstrap: blocks of 10 consecutive views within a video; the training reference is kept fixed."""
    s = s.sort_values(["group", "frame"]); b = s["group"] + "_" + (s.groupby("group").cumcount() // 10).astype(str)
    q = [a.to_numpy() for _, a in s[c].groupby(b)]; rng = np.random.default_rng(0)
    r = [np.concatenate([q[i] for i in rng.integers(0, len(q), len(q))]).mean() for _ in range(5000)]
    return [round(float(a), 3) for a in (s[c].mean(), *np.percentile(r, [2.5, 97.5]))]
no110 = val[val["group"] != "110m"]
rule = {p: {"gain_dB": interval(val, "potential_" + p), "without_110m_dB": interval(no110, "potential_" + p)} for p in PARTS}
for p in PARTS:
    a, b = rule[p]["gain_dB"], rule[p]["without_110m_dB"]; rule[p]["target"] = bool(a[0] >= 0.5 and a[1] > 0 and b[0] >= 0.3)
targets = sorted([p for p in PARTS if rule[p]["target"]], key=lambda p: -rule[p]["gain_dB"][0])
share = val[PARTS].mean() - pd.Series({p: val["group"].map(level[p]).mean() for p in PARTS})
oracles = {c: {"val": interval(val, c), "train": round(float(train[c].mean()), 3)} for c in ("gain_matrix", "gain_colour_map", "gain_shift", "gain_two_seed_mean")}
report = {"experiment": "E15.06 sources of the gap between training and validation views", "views": {"val": len(val), "train": len(train)}, "val_PSNR": v,
          "train_PSNR": float(train["PSNR"].mean()), "share_of_gap": (share / share.sum()).round(3).to_dict(), "potential": rule, "targets": targets, "oracles_dB": oracles, "test_images_opened": 0}
(OUT / "E15_06_summary.json").write_text(json.dumps(report, indent=2))
pd.concat([val, train]).to_csv(OUT / "per_view.csv", index=False)
np.savez_compressed(OUT / "maps_20px.npz", error_photo=np.stack([r[1] for r in res]), shared_random=np.stack([r[2] for r in res]), inverse_depth=depth20, rows=ROWS)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
t = pd.concat({s: x.groupby("group")[["MSE", *PARTS]].mean().reindex(GROUPS) * 1e4 for s, x in (("val", val), ("train", train))})
t.loc[("val", "all"), :], t.loc[("train", "all"), :] = val[["MSE", *PARTS]].mean() * 1e4, pd.Series({p: val["group"].map(train.groupby("group")[p].mean()).mean() for p in ["MSE", *PARTS]}) * 1e4
print("\nSquared error x 10^4 and its four parts ('train all' uses the altitude mix of the validation views)\n" + t.round(2).to_string())
print("\nShare of the val - train gap (MSE):", report["share_of_gap"])
print("\nPSNR gain on validation views if a part fell to its training level: mean [95% block interval]\n" + pd.DataFrame(rule).T.to_string())
print("\nOracles that use the photo, measured on one seed and applied to the other (dB)\n" + pd.DataFrame(oracles).T.to_string())
print("\nBy altitude\n" + d.groupby(["split", "group"])[["PSNR", "gain_matrix", "gain_colour_map", "gain_shift", "gain_two_seed_mean", "shift_px", "fine_contrast_ratio"]].mean().reindex(GROUPS, level=1).round(3).to_string())
print("\ngeometry, control with the opposite shift (x 10^4, expected below 0): val", round(val["geometry_opposite"].mean() * 1e4, 2), "| train", round(train["geometry_opposite"].mean() * 1e4, 2))
print("\nTARGETS BY THE FIXED RULE:", targets or "none")
archive = Path(shutil.make_archive(str(WORK / "4px_zeit_E15_06_results"), "zip", OUT))
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
say("E15.06 CELL DONE")
