# Cell E11.03 — BASELINES ON HELD-OUT ALTITUDES: Mip-Splatting and Pixel-GS, official code, 30,000 iterations
# ONE SPLIT PER ACCOUNT: change only the SPLIT line below ("A", "B", "C" or "D"). GPU T4 x2 strongly preferred.
# Run after R0.01, R0.02b, R0.03b, R0.03. Internet: On. No Kaggle input is needed. Test images never opened.
# Safe to rerun in the same session: finished methods are skipped.
#
# Same splits, training images, initial points and metrics as the Kerbl models of E10.01 (A, B) and E10.03 (C, D).
# Trainer, renderer and settings are those of E11.02.
import hashlib, io, json, os, re, shutil, subprocess, sys, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import numpy as np
import pandas as pd
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

SPLIT = "A"                        # <<<<<< CHANGE THIS: "A", "B", "C" or "D"
METHODS = ["mip", "pix"]

# unseen altitudes, training images, initial points seen by at least two of them (values printed by E10.01 and E10.03)
UNSEEN, N_TRAIN, N_KEPT = {"A": (["160m", "257m"], 358, 614922), "B": (["350m", "450m"], 428, 757910),
                           "C": (["110m", "200m"], 351, 661842), "D": (["55m"], 420, 820569)}[SPLIT]
# earlier results on the same views: PSNR, SSIM, LPIPS on unseen altitudes, then PSNR on validation views of seen altitudes
EARLIER = {"A": {"Kerbl 3DGS": (15.728, .508, .470, 21.867), "control": (19.368, .630, .335, 22.133), "ours": (18.224, .598, .363, 24.140), "ours_between": (21.403, .680, .288, 24.052)},
           "B": {"Kerbl 3DGS": (21.740, .551, .345, 22.858), "control": (22.177, .557, .337, 22.427), "ours": (22.773, .561, .330, 24.729), "ours_between": (22.529, .560, .332, 24.587)},
           "C": {"Kerbl 3DGS": (19.659, .671, .324, 21.890), "control": (20.413, .695, .295, 22.127), "ours": (20.845, .706, .284, 24.339), "ours_between": (22.271, .752, .240, 24.045)},
           "D": {"Kerbl 3DGS": (20.658, .722, .311, 21.997), "control": (20.215, .720, .310, 22.787), "ours": (20.668, .724, .303, 24.764), "ours_between": (19.834, .721, .304, 24.386)}}[SPLIT]

T0 = time.time()
WORK, TMP, DATA = Path("/kaggle/working"), Path("/tmp/e9_01"), Path(f"/tmp/e11_03_{SPLIT}")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / f"3dgs_research/4px_zeit/E11/E11_03_split{SPLIT}"
MODELS = WORK / f"4px_zeit_E11_03_split{SPLIT}_models"
for p in (OUT, MODELS, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, ITERS, N_POINTS = "cuda", 1600, 900, 30000, 1398805
SMOKE = {"iterations": 900, "densify_until_iter": 650}
SOURCE = {"mip": ("Mip-Splatting", "https://github.com/autonomousvision/mip-splatting.git", "dda02ab5ecf45d6edb8c540d9bb65c7e451345a9", "kernel_size"),
          "pix": ("Pixel-GS", "https://github.com/zhengzhang01/Pixel-GS.git", "05c9d557aa3749bb1ff05e2627943afdd9c18ffd", "depth_threshold")}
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
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, cv2"], check=True)
for folder, need in ((WORK, 7), (DATA, 16)):
    if shutil.disk_usage(folder).free < need * 2**30:
        raise RuntimeError(f"Need {need} GB free in {folder}.")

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
poses["role"] = np.where(poses["group"].isin(UNSEEN), "unseen", np.where(poses["split"] == "train", "train", "seen_val"))
if (poses["role"] == "train").sum() != N_TRAIN:
    raise RuntimeError(f"Expected {N_TRAIN} training images")
poses.to_csv(DATA / "poses.csv", index=False)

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

# ---------------------------------------------------------------- 2. COLMAP scenes: full (training images of this split)
# Images are lossless PNGs of the exact 1600x900 pixels that the Kerbl loader produces from the 4K files.
# Reason: both old loaders keep every decoded 4K image in RAM (about 13 GB per process).
train_rows = np.flatnonzero(poses["role"] == "train")
SCENES = {"full": train_rows}
if not (DATA / "scenes.done").is_file():
    (DATA / "images").mkdir(exist_ok=True)
    gt = np.load(gt_file, mmap_mode="r")
    def write(rows):
        for k in rows:
            Image.fromarray(np.array(gt[k])).save(DATA / "images" / (Path(poses["image"].iloc[k]).stem + ".png"), compress_level=1)
    split_rows(train_rows, write)
    with zipfile.ZipFile(data_zip) as z:
        member = {m.lower().replace("\\", "/"): m for m in z.namelist()}
        cams, pts, total, ids = {}, [], 0, set(poses["image_id"].iloc[train_rows].astype(int))
        for line in io.TextIOWrapper(z.open(member["sparse/cameras.txt"]), "utf-8-sig"):
            f = line.split()
            if not f or f[0].startswith("#"):
                continue
            p = f[4:] if f[1] == "PINHOLE" else [f[4], *f[4:]]        # SIMPLE_PINHOLE: fx = fy = f
            if f[1] not in ("PINHOLE", "SIMPLE_PINHOLE") or len(p) != 4:
                raise RuntimeError(f"Unexpected camera line: {line[:80]}")
            cams[int(f[0])] = " ".join([f[0], "PINHOLE", f[2], f[3], *p])
        for line in io.TextIOWrapper(z.open(member["sparse/points3d.txt"]), "utf-8-sig"):
            f = line.split()
            if f and not f[0].startswith("#"):
                total += 1
                if len(set(map(int, f[8::2])) & ids) >= 2:
                    pts.append(f[1:7])
    if (total, len(pts)) != (N_POINTS, N_KEPT):
        raise RuntimeError(f"Expected {N_KEPT:,} of {N_POINTS:,} initial points, found {len(pts):,} of {total:,}")
    a = np.array(pts, dtype=np.float64); del pts
    v = np.zeros(len(a), dtype=[(n, "f4") for n in ("x", "y", "z", "nx", "ny", "nz")] + [(n, "u1") for n in ("red", "green", "blue")])
    for i, n in enumerate(("x", "y", "z", "red", "green", "blue")):
        v[n] = a[:, i]
    for s, rows in SCENES.items():
        sparse = DATA / s / "sparse/0"; sparse.mkdir(parents=True, exist_ok=True)
        link = DATA / s / "images"
        if not link.exists():
            link.symlink_to(DATA / "images")
        t = poses.iloc[rows]
        with open(sparse / "images.txt", "w") as g:
            for r in t[["image_id", "qw", "qx", "qy", "qz", "tx", "ty", "tz", "camera_id", "image"]].itertuples(index=False):
                g.write(" ".join(str(c) for c in r[:-1]) + f" {Path(r[-1]).stem}.png\n\n")     # empty observation line: not used
        (sparse / "cameras.txt").write_text("\n".join(cams[int(c)] for c in sorted(set(t["camera_id"]))) + "\n")
        PlyData([PlyElement.describe(v, "vertex")]).write(str(sparse / "points3D.ply"))
    (DATA / "scenes.done").write_text("ok")
say(f"split {SPLIT}: unseen {UNSEEN}, {len(train_rows)} training images, {N_KEPT:,} of {N_POINTS:,} initial points")

# ---------------------------------------------------------------- 3. official code, one private rasterizer per method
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

TRAINER = r'''
# Runs the unmodified official train.py. Training images are kept as uint8 (same values: uint8 / 255) to save RAM.
import json, runpy, sys, types
code, lib, report = sys.argv[1:4]
sys.path[:0] = [lib, code]
import torch
try:
    import open3d                                  # Mip-Splatting imports it but never uses it
except ImportError:
    sys.modules["open3d"] = types.ModuleType("open3d")
import scene
import utils.camera_utils as cu
GPU = "cuda" if torch.cuda.is_available() else "cpu"

class LeanCamera(cu.Camera):
    ready = False
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.ready = True
    @property
    def original_image(self):
        return self._bytes.to(GPU if self.ready else "cpu").float() / 255.0
    @original_image.setter
    def original_image(self, x):
        self._bytes = (x * 255).round().byte().cpu()

cu.Camera = LeanCamera
sys.argv = [code + "/train.py"] + sys.argv[4:]
runpy.run_path(sys.argv[0], run_name="__main__")
open(report, "w").write(json.dumps({"peak_GB": torch.cuda.max_memory_allocated() / 2**30 if GPU == "cuda" else 0}))
'''
RENDERER = r'''
# Renders unseen-altitude views, seen validation views and 1/9 of the training views with the official renderer of the method; float32, not clamped.
import json, sys
from types import SimpleNamespace
code, lib, method, ply, poses_csv, out, n_max, W, H = sys.argv[1:]
sys.path[:0] = [lib, code]
import numpy as np
import pandas as pd
import torch
import scene
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2
W, H = int(W), int(H)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FX = 0.853690 * W
poses = pd.read_csv(poses_csv)
rows = np.concatenate([np.flatnonzero(poses["role"] != "train"), np.flatnonzero(poses["role"] == "train")[::9]])[:int(n_max)]
model = GaussianModel(3)
model.load_ply(ply)
model.active_sh_degree = 3
fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
extra = {"kernel_size": 0.1} if method == "mip" else {}
bg = torch.zeros(3, device=DEV)
images = np.lib.format.open_memmap(out + ".npy", mode="w+", dtype=np.float32, shape=(len(rows), 3, H, W))
with torch.no_grad():
    for i, k in enumerate(rows):
        r = poses.iloc[k]
        q = np.array([r.qw, r.qx, r.qy, r.qz], float); w, x, y, z = q / np.linalg.norm(q)
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
        view = torch.tensor(getWorld2View2(R.T, np.array([r.tx, r.ty, r.tz], float))).transpose(0, 1).to(DEV)
        cam = SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view,
                              full_proj_transform=view @ proj, camera_center=view.inverse()[3, :3])
        images[i] = render(cam, model, pipe, bg, **extra)["render"].cpu().numpy()
images.flush()
alpha = model.get_opacity[:, 0]
open(out + ".json", "w").write(json.dumps({"rows": rows.tolist(), "gaussians": len(alpha), "alpha_below_0.005": int((alpha < 0.005).sum())}))
'''
SCORER = r'''
# Same metric calls as E9.03 and E10: PSNR on the raw render, Kerbl SSIM, LPIPS-VGG (Kerbl repo).
import json, sys
repo, method, renders, poses_csv, gt_file, out, dev = sys.argv[1:]
sys.path.insert(0, repo)
import numpy as np
import pandas as pd
import torch
from PIL import Image
from utils.loss_utils import ssim
from lpipsPyTorch.modules.lpips import LPIPS
poses, info = pd.read_csv(poses_csv), json.load(open(renders + ".json"))
imgs, GT = np.load(renders + ".npy", mmap_mode="r"), np.load(gt_file, mmap_mode="r")
lpips, rows, shown = LPIPS("vgg", "0.1").to(dev).eval(), [], set()
with torch.no_grad():
    for i, k in enumerate(info["rows"]):
        p = poses.iloc[k]
        img = torch.from_numpy(np.array(imgs[i])).to(dev)
        ref = torch.from_numpy(np.array(GT[k])).to(dev).permute(2, 0, 1).float() / 255
        r = {"arm": method, "image": p["image"], "group": p["group"], "frame": p["frame"], "split": p["split"], "role": p["role"],
             "PSNR": (-10 * torch.log10(torch.mean((img - ref) ** 2))).item()}
        if p["role"] != "train":
            r["SSIM"], r["LPIPS"] = ssim(img, ref).item(), lpips(img[None], ref[None]).item()
            if p["group"] not in shown:
                shown.add(p["group"])
                jpg = (img.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
                Image.fromarray(jpg).save(f"{out}_{p['group']}.jpg", quality=92)
        rows.append(r)
d = pd.DataFrame(rows)
if not np.isfinite(d["PSNR"]).all():
    raise RuntimeError("Non-finite PSNR")
d.to_csv(out + "_per_view.csv", index=False)
'''
script = {}
for n, text in (("trainer", TRAINER), ("renderer", RENDERER), ("scorer", SCORER)):
    script[n] = DATA / f"e11_03_{n}.py"
    script[n].write_text(text, encoding="utf-8"); shutil.copy(script[n], OUT)

# ---------------------------------------------------------------- 4. run: smoke test, then 30,000 iterations; one method per GPU
RUNNING, STOP = set(), threading.Event()
def ply_of(m):
    return MODELS / m / f"point_cloud/iteration_{ITERS}/point_cloud.ply"

def run(tag, cmd, gpu, cwd, total=None):
    """Run one process with a log file; print progress when total is given."""
    if STOP.is_set():
        raise RuntimeError("stopped")
    log = OUT / f"{tag}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    start, shown = time.time(), 0
    with open(log, "w") as f:
        proc = subprocess.Popen([sys.executable, *map(str, cmd)], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
    RUNNING.add(proc)
    while proc.poll() is None:
        time.sleep(5)
        if total:
            text = log.read_text(errors="replace")[-4000:]
            steps = re.findall(rf"(\d+)/{total} \[", text)
            if steps and int(steps[-1]) // 2500 > shown:
                it = int(steps[-1]); shown = it // 2500
                loss = re.findall(r"Loss=([\d.]+)", text)
                say(f"gpu{gpu} {tag}: iter {it}/{total}, loss {loss[-1] if loss else '?'}, "
                    f"about {(time.time() - start) / it * (total - it) / 60:.0f} min left")
    RUNNING.discard(proc)
    if proc.returncode:
        tail = "\n".join(log.read_text(errors="replace").replace("\r", "\n").splitlines()[-25:])
        raise RuntimeError(f"{tag} failed (exit {proc.returncode}). Last log lines:\n{tail}")
    return (time.time() - start) / 60

def pipeline(m, gpu):
    title, code, lib = SOURCE[m][0], DATA / f"{m}_code", DATA / f"{m}_lib"
    def train(tag, scene, model_dir, iters, *more):
        shutil.rmtree(model_dir, ignore_errors=True)                   # leftovers of an interrupted run
        return run(tag, [script["trainer"], code, lib, DATA / f"{tag}_report.json", "-s", DATA / scene, "-m", model_dir,
                         "--iterations", iters, "--resolution", W, "--data_device", "cpu", "--sh_degree", 3, "--lambda_dssim", 0.2,
                         "--save_iterations", iters, "--test_iterations", -1, "--port", 0, *more],     # port 0: any free port
                   gpu, code, iters)
    def score(tag, ply, n_max):
        run(f"{tag}_render", [script["renderer"], code, lib, m, ply, DATA / "poses.csv", DATA / tag, n_max, W, H], gpu, code)
        run(f"{tag}_score", [script["scorer"], REPO, m, DATA / tag, DATA / "poses.csv", gt_file, (OUT if tag == m else DATA) / tag, DEV], gpu, REPO)
    if (OUT / f"{m}_done.json").is_file() and ply_of(m).is_file():
        say(f"{title}: already finished"); return
    if not (OUT / f"{m}_trained.json").is_file() or not ply_of(m).is_file():
        n = SMOKE["iterations"]
        # The smoke test uses all training images: Mip-Splatting enlarges every point that no camera sees,
        # so a few images only would need more than 25 GB on the GPU.
        t = train(f"{m}_smoke", "full", DATA / f"{m}_smoke_model", n, "--densify_until_iter", SMOKE["densify_until_iter"])
        score(f"{m}_smoke", DATA / f"{m}_smoke_model/point_cloud/iteration_{n}/point_cloud.ply", 3)
        shutil.rmtree(DATA / f"{m}_smoke_model")
        say(f"gpu{gpu} {title}: smoke test passed ({t:.1f} min); training on {len(train_rows)} images starts")
        minutes = train(m, "full", MODELS / m, ITERS)
        report = json.loads((DATA / f"{m}_report.json").read_text())
        (OUT / f"{m}_trained.json").write_text(json.dumps({"train_minutes": minutes, **report, "sha256": sha(ply_of(m)),
                                                           "ply_MB": ply_of(m).stat().st_size / 2**20}))
    say(f"gpu{gpu} {title}: training done, scoring")
    score(m, ply_of(m), 9999)
    render_info = json.loads((DATA / f"{m}.json").read_text()); render_info.pop("rows")
    (DATA / f"{m}.npy").unlink()
    info = {"method": title, "commit": SOURCE[m][2], **render_info, **json.loads((OUT / f"{m}_trained.json").read_text())}
    (OUT / f"{m}_done.json").write_text(json.dumps(info, indent=2))
    say(f"gpu{gpu} {title}: DONE")

# Download the LPIPS weights once, before the two methods need them.
subprocess.run([sys.executable, "-c", "from lpipsPyTorch.modules.lpips import LPIPS; LPIPS('vgg', '0.1')"], cwd=REPO, check=True)
gpus = Queue()
n_gpu = max(1, torch.cuda.device_count())
for g in range(n_gpu):
    gpus.put(g)
if n_gpu < len(METHODS):
    print("WARNING: one GPU only. The two methods run one after the other and may not fit in 12 hours; set METHODS to a single one.")
failed = {}
def worker(m):
    g = gpus.get()
    try:
        pipeline(m, g)
    except Exception as e:
        failed[m] = str(e)
        print(f"\n{SOURCE[m][0]} FAILED: {e}\n", flush=True)
    finally:
        gpus.put(g)
threads = [threading.Thread(target=worker, args=(m,), daemon=True) for m in METHODS]
try:
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(1)
except BaseException:                                                   # Stop button: do not leave trainings behind
    STOP.set()
    for proc in list(RUNNING):
        proc.kill()
    raise

# ---------------------------------------------------------------- 5. table
done = [m for m in SOURCE if (OUT / f"{m}_done.json").is_file()]
rows = [{"model": k, **dict(zip(("unseen_PSNR", "SSIM", "LPIPS", "seen_val_PSNR"), v))} for k, v in EARLIER.items()]
infos = {}
for m in done:
    d, infos[m] = pd.read_csv(OUT / f"{m}_per_view.csv"), json.loads((OUT / f"{m}_done.json").read_text())
    u, v = d[d["role"] == "unseen"], d[d["role"] == "seen_val"]
    if len(u) != (poses["role"] == "unseen").sum() or len(v) != (poses["role"] == "seen_val").sum():
        raise RuntimeError(f"{m}: missing views")
    rows.append({"model": infos[m]["method"], "unseen_PSNR": u["PSNR"].mean(), "SSIM": u["SSIM"].mean(), "LPIPS": u["LPIPS"].mean(), "seen_val_PSNR": v["PSNR"].mean(),
                 "train_PSNR": d.loc[d["role"] == "train", "PSNR"].mean(), "below_18dB": int((u["PSNR"] < 18).sum()), "views": len(u),
                 "gaussians": infos[m]["gaussians"], "train_min": infos[m]["train_minutes"], "peak_GB": infos[m]["peak_GB"],
                 **pd.concat([u, v]).groupby("group")["PSNR"].mean().reindex(GROUPS).to_dict()})
table = pd.DataFrame(rows)
table.to_csv(OUT / "E11_03_table.csv", index=False)
(OUT / "E11_03_summary.json").write_text(json.dumps({"experiment": f"E11.03 baselines, split {SPLIT}", "unseen": UNSEEN, "methods": infos, "failed": failed,
    "test_images_opened": 0, "settings": "official defaults of each repository, 30,000 iterations, 1600x900",
    "changes": ["images stored as uint8 in RAM", "input PNGs already resized to 1600x900", "<cstdint> include if missing"]}, indent=2))
archive = Path(shutil.make_archive(str(WORK / f"4px_zeit_E11_03_split{SPLIT}_results"), "zip", OUT))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(f"\nSplit {SPLIT}, unseen altitudes {UNSEEN}\n" + table.drop(columns=GROUPS, errors="ignore").round(3).to_string(index=False))
if done:
    print("\nPSNR by altitude\n" + table[table["model"].isin([SOURCE[m][0] for m in done])][["model", *GROUPS]].round(2).to_string(index=False))
print("\nZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB | SHA256 {sha(archive)}")
print("MODELS:", MODELS)
if failed:
    raise RuntimeError(f"Failed: {sorted(failed)}. Send this output; finished methods are kept in the ZIP.")
say(f"E11.03 SPLIT {SPLIT} CELL DONE")
