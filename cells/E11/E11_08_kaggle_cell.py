# Cell E11.08 — RE-SCORE Mip-Splatting and Pixel-GS WITH RENDERS CLAMPED TO [0, 1]
# GPU T4 (x2 preferred) | validation images only, test images never opened | nothing is trained | no setting to change
# Inputs: 4px-zeit-e11-02-models, 4px-zeit-e11-02-mip-models (the two original models)
#         and the dataset made from 4px_zeit_E9_06_others_models.zip (the two improved models)
# New session: R0.01, R0.02b, R0.03b, R0.03 first. Internet: On. Safe to rerun: finished models are skipped.
# Why: the Kerbl renderer clamps its image to [0, 1] by itself; the renderers of these two methods do not, so their earlier
# scores were computed on unclamped images. Kerbl scores (original and improved) are already clamped and do not change.
# Check: the score without clamping must reproduce the earlier score within 0.05 dB.
import hashlib, io, json, os, shutil, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import numpy as np
import pandas as pd
import torch
from PIL import Image

T0 = time.time()
WORK, INPUT, TMP, DATA = Path("/kaggle/working"), Path("/kaggle/input"), Path("/tmp/e9_01"), Path("/tmp/e11_08")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / "3dgs_research/4px_zeit/E11/E11_08_clamped"
for p in (OUT, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H = "cuda", 1600, 900
FX = 0.853690 * W
METHODS, ARMS = ["mip", "pix"], ["base", "ours"]
SOURCE = {"mip": ("Mip-Splatting", "https://github.com/autonomousvision/mip-splatting.git", "dda02ab5ecf45d6edb8c540d9bb65c7e451345a9", "kernel_size"),
          "pix": ("Pixel-GS", "https://github.com/zhengzhang01/Pixel-GS.git", "05c9d557aa3749bb1ff05e2627943afdd9c18ffd", "depth_threshold")}
NAME = {"mip": "Mip-Splatting", "pix": "Pixel-GS"}
BASE_SHA = {"mip": "cc8843abc4a73f503cdae7ec31dd6ff7f46e769baca5fb4536f4036e677d74d6",
            "pix": "3ab9cd77b99562779af436fa634474d4d0fa1f65dc2b760cfce4fd24631794fd"}
EARLIER = {"mip_base": 23.494, "pix_base": 22.865, "mip_ours": 25.222, "pix_ours": 25.172}     # E9.06, not clamped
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
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, diff_gaussian_rasterization, fused_ssim"], check=True)

files = [p for p in INPUT.rglob("point_cloud.ply")]
PLY = {}
for m in METHODS:
    likely = sorted((p for p in files if "iteration_30000" in p.as_posix()), key=lambda p: f"/{m}/" not in p.as_posix())
    PLY[f"{m}_base"] = next((p for p in likely if sha(p) == BASE_SHA[m]), None)
    found = [p for p in files if f"/{m}/ours/iteration_35000/" in p.as_posix()]
    if len(found) > 1 and len({sha(p) for p in found}) > 1:
        raise RuntimeError(f"Several different improved {NAME[m]} models among the inputs: {found}")
    PLY[f"{m}_ours"] = found[0] if found else None             # no recorded SHA256; the PSNR check identifies it
missing = [t for t, p in PLY.items() if p is None]
if missing:
    raise RuntimeError(f"Models not found among the inputs: {missing}. See the list of inputs at the top of this cell. Found: {[str(p) for p in files]}")
PLY_SHA = {t: sha(p) for t, p in PLY.items()}
for t, p in PLY.items():
    print(f"{t}: {p}, SHA256 {PLY_SHA[t][:12]}")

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

val = poses[poses["split"] == "val"].reset_index(drop=True)
val.to_csv(DATA / "val.csv", index=False)
gt_file = DATA / "gt_val_uint8.npy"
gt = np.lib.format.open_memmap(gt_file, mode="w+", dtype=np.uint8, shape=(len(val), H, W, 3))
def load(rows):
    with zipfile.ZipFile(data_zip) as z:
        for k in rows:
            raw = io.BytesIO(z.read("images/" + val["image"].iloc[k]))
            gt[k] = np.array(Image.open(raw).convert("RGB").resize((W, H)))
with ThreadPoolExecutor(4) as pool:
    list(pool.map(load, np.array_split(np.arange(len(val)), 4)))
gt.flush(); del gt
say(f"{len(val)} validation images ready")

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
    list(pool.map(prepare, METHODS))

# ---------------------------------------------------------------- 3. worker
WORKER = r'''
import importlib.util, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from PIL import Image

cfg, split, arm = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], sys.argv[3]
tag = f"{split}_{arm}"
MIP = split == "mip"
# Metrics come from the Kerbl repo (as in every other experiment), model and renderer from the method's own repo.
sys.path.insert(0, cfg["repo"])
from lpipsPyTorch.modules.lpips import LPIPS
sys.path.pop(0)
sys.path[:0] = [cfg["lib"][split], cfg["code"][split]]
import scene
import diff_gaussian_rasterization
assert diff_gaussian_rasterization.__file__.startswith(cfg["lib"][split]) and scene.__file__.startswith(cfg["code"][split])
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render as official_render
# Loaded last: this file imports diff_gaussian_rasterization, which must already be the method's own build.
spec = importlib.util.spec_from_file_location("kerbl_loss_utils", cfg["repo"] + "/utils/loss_utils.py")
kerbl_loss = importlib.util.module_from_spec(spec); spec.loader.exec_module(kerbl_loss)
ssim = kerbl_loss.ssim
from utils.graphics_utils import focal2fov, getProjectionMatrix

DEV, W, H, FX, OUT = cfg["dev"], cfg["w"], cfg["h"], cfg["fx"], Path(cfg["out"])
T0 = time.time()
def say(msg):
    print(f"{tag:10s} {(time.time() - T0) / 60:5.1f} min | {msg}", flush=True)

def q2r(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)

poses = pd.read_csv(cfg["poses"])                          # all 594 cameras: Pixel-GS needs the scene extent of the training cameras
val = pd.read_csv(cfg["val"])
def rt(t):
    R, T = q2r(t[["qw", "qx", "qy", "qz"]].to_numpy(float)), t[["tx", "ty", "tz"]].to_numpy(float)
    return R, T, -np.einsum("nji,nj->ni", R, T)
C_TRAIN = rt(poses[poses["split"] == "train"])[2]
EXTENT = 1.1 * np.linalg.norm(C_TRAIN - C_TRAIN.mean(0), axis=1).max()
EXTRA = {"kernel_size": 0.1} if MIP else {"depth_threshold": 0.37 * float(EXTENT)}      # official values, as in E9.06
R_ALL, T_ALL, C_ALL = rt(val)
gpu = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
PROJ = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
def camera(k):
    m = np.eye(4); m[:3, :3] = R_ALL[k]; m[:3, 3] = T_ALL[k]
    view = gpu(m).transpose(0, 1)
    return SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H,
                           world_view_transform=view, full_proj_transform=view @ PROJ,
                           camera_center=gpu(C_ALL[k]), image_name=val["image"].iloc[k])
GT = np.load(cfg["gt"], mmap_mode="r")
model = GaussianModel(3)
model.load_ply(cfg["ply"][tag])
model.active_sh_degree = 3
pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
BG = torch.zeros(3, device=DEV)
lpips = LPIPS("vgg", "0.1").to(DEV).eval()
psnr = lambda a, b: (-10 * torch.log10(torch.mean((a - b) ** 2))).item()
rows, shown = [], set()
with torch.no_grad():
    for k in range(len(val)):
        raw = official_render(camera(k), model, pipe, BG, **EXTRA)["render"]
        img, ref = raw.clamp(0, 1), torch.from_numpy(np.array(GT[k])).to(DEV).permute(2, 0, 1).float() / 255
        g = val["group"].iloc[k]
        rows.append({"model": split, "arm": arm, "image": val["image"].iloc[k], "group": g, "frame": val["frame"].iloc[k],
                     "PSNR": psnr(img, ref), "SSIM": ssim(img, ref).item(), "LPIPS": lpips(img[None], ref[None]).item(),
                     "PSNR_raw": psnr(raw, ref), "SSIM_raw": ssim(raw, ref).item(), "LPIPS_raw": lpips(raw[None], ref[None]).item(),
                     "clipped_share": ((raw < 0) | (raw > 1)).float().mean().item()})
        if g not in shown:
            shown.add(g)
            Image.fromarray((img * 255).byte().permute(1, 2, 0).cpu().numpy()).save(OUT / f"{tag}_{g}.jpg", quality=92)
d = pd.DataFrame(rows)
if not np.isfinite(d["PSNR"]).all():
    raise RuntimeError("Non-finite PSNR")
if abs(d["PSNR_raw"].mean() - cfg["earlier"][tag]) > 0.05:
    raise RuntimeError(f"Without clamping this model scores {d['PSNR_raw'].mean():.3f} dB, earlier {cfg['earlier'][tag]} dB")
d.to_csv(OUT / f"{tag}_per_view.csv", index=False)
(OUT / f"{tag}_done.json").write_text(json.dumps({"tag": tag, "gaussians": len(model.get_opacity)}))
say(f"PSNR {d['PSNR'].mean():.3f} dB (without clamping {d['PSNR_raw'].mean():.3f}) DONE")
'''
worker, cfg_file = DATA / "e11_08_worker.py", DATA / "e11_08_cfg.json"
worker.write_text(WORKER, encoding="utf-8"); shutil.copy(worker, OUT)
subprocess.run([sys.executable, "-c", "from lpipsPyTorch.modules.lpips import LPIPS; LPIPS('vgg', '0.1')"], cwd=REPO, check=True)
cfg_file.write_text(json.dumps({"repo": str(REPO), "ply": {t: str(p) for t, p in PLY.items()}, "earlier": EARLIER,
                                "code": {m: str(DATA / f"{m}_code") for m in METHODS}, "lib": {m: str(DATA / f"{m}_lib") for m in METHODS},
                                "poses": str(TMP / "poses.csv"), "val": str(DATA / "val.csv"), "fx": FX, "gt": str(gt_file),
                                "out": str(OUT), "dev": DEV, "w": W, "h": H}))

# ---------------------------------------------------------------- 4. run, one model per GPU
gpus = Queue()
for g in range(max(1, torch.cuda.device_count())):
    gpus.put(g)
failed = {}
def job(t):
    if (OUT / f"{t}_done.json").is_file():
        return
    g = gpus.get()
    try:
        say(f"gpu{g}: scoring {t}")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
        r = subprocess.run([sys.executable, str(worker), str(cfg_file), *t.split("_")], cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        (OUT / f"{t}.log").write_text(r.stdout)
        if r.returncode:
            failed[t] = "\n".join(r.stdout.splitlines()[-25:])
        else:
            say(r.stdout.strip().splitlines()[-1])
    finally:
        gpus.put(g)
with ThreadPoolExecutor(gpus.qsize()) as pool:
    list(pool.map(job, [f"{m}_{a}" for a in ARMS for m in METHODS]))
if failed:
    raise RuntimeError("Send this output; finished models are kept.\n" + "\n\n".join(f"{t} FAILED\n{x}" for t, x in failed.items()))

# ---------------------------------------------------------------- 5. table
d = pd.concat([pd.read_csv(OUT / f"{m}_{a}_per_view.csv") for m in METHODS for a in ARMS])
rows = []
for (m, a), v in d.groupby(["model", "arm"]):
    if len(v) != 75:
        raise RuntimeError(f"{m} {a}: {len(v)} validation views")
    rows.append({"model": m, "arm": a, **v[["PSNR", "PSNR_raw", "SSIM", "SSIM_raw", "LPIPS", "LPIPS_raw", "clipped_share"]].mean().to_dict(), "min_PSNR": v["PSNR"].min(),
                 "below_18dB": int((v["PSNR"] < 18).sum()), **v.groupby("group")["PSNR"].mean().reindex(GROUPS).to_dict()})
table = pd.DataFrame(rows)
table.to_csv(OUT / "E11_08_table.csv", index=False)
(OUT / "E11_08_summary.json").write_text(json.dumps({"experiment": "E11.08 clamped re-scoring", "ply_sha256": PLY_SHA, "earlier_unclamped": EARLIER, "test_images_opened": 0}, indent=2))
archive = Path(shutil.make_archive(str(WORK / "4px_zeit_E11_08_results"), "zip", OUT))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nValidation, 75 views; columns with _raw are without clamping\n" + table.drop(columns=GROUPS).round(4).to_string(index=False))
print("\nPSNR by altitude, clamped\n" + table[["model", "arm", *GROUPS]].round(2).to_string(index=False))
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
say("E11.08 CELL DONE")
