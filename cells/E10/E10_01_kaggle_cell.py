# Cell E10.01 — KERBL BASELINES WITH TWO ALTITUDES HELD OUT (2 trainings, 30,000 iterations each)
# GPU T4 x2 strongly preferred (one split per GPU) | test images never opened
# Run after R0.01, R0.02b, R0.03b, R0.03. Internet: On. No Kaggle input is needed.
# Safe to rerun in the same session: finished splits are skipped.
#
#   splitA  unseen altitudes 160 m and 257 m  (interpolation between flight levels)
#   splitB  unseen altitudes 350 m and 450 m  (extrapolation upwards)
# Same training command as Z1.01. Points seen by fewer than two kept training images are dropped,
# so the initial point cloud holds nothing that only the unseen altitudes could provide.
import hashlib, io, json, os, re, shutil, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

T0 = time.time()
WORK, TMP, DATA = Path("/kaggle/working"), Path("/tmp/e9_01"), Path("/tmp/e10")
REPO = WORK / "3DGSQ1_Ipr28"
OUT = WORK / "3dgs_research/4px_zeit/E10/E10_01_kerbl"
MODELS = WORK / "4px_zeit_E10_01_models"
for p in (OUT, MODELS, TMP, DATA):
    p.mkdir(parents=True, exist_ok=True)
DEV, W, H, ITERS = "cuda", 1600, 900, 30000
UNSEEN = {"splitA": ["160m", "257m"], "splitB": ["350m", "450m"]}
GROUPS = ["55m", "110m", "160m", "200m", "257m", "350m", "450m"]
N_TRAIN = {"splitA": 358, "splitB": 428}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def say(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)

# ---------------------------------------------------------------- 1. inputs
if DEV == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("Enable the GPU T4 accelerator.")
for i in range(torch.cuda.device_count()):
    free = torch.cuda.mem_get_info(i)[0] / 2**30
    if free < 12:
        raise RuntimeError(f"GPU {i} has only {free:.1f} GB free. Restart the kernel (files are kept), then run only this cell.")
if not (REPO / "gaussian_renderer/__init__.py").is_file():
    raise RuntimeError("Run R0.01, R0.02b, R0.03b and R0.03 first.")
subprocess.run([sys.executable, "-c", "import torch, simple_knn._C, diff_gaussian_rasterization, fused_ssim"], check=True)
if shutil.disk_usage(WORK).free < 3 * 2**30:
    raise RuntimeError("Need 3 GB free in /kaggle/working.")
if shutil.disk_usage(DATA).free < 6 * 2**30:
    raise RuntimeError("Need 6 GB free in /tmp.")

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
say("inputs ready")

gt_file, gt_done = TMP / "gt_uint8.npy", TMP / "gt.done"
if not gt_done.is_file():
    gt = np.lib.format.open_memmap(gt_file, mode="w+", dtype=np.uint8, shape=(len(poses), H, W, 3))
    def load(rows):
        with zipfile.ZipFile(data_zip) as z:
            for k in rows:
                raw = io.BytesIO(z.read("images/" + poses["image"].iloc[k]))
                gt[k] = np.array(Image.open(raw).convert("RGB").resize((W, H)))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(load, np.array_split(np.arange(len(poses)), 4)))
    gt.flush(); del gt
    gt_done.write_text("ok")
say(f"{len(poses)} train/val images ready")

# ---------------------------------------------------------------- 2. one COLMAP scene per split
keep = {s: poses[(poses["split"] == "train") & ~poses["group"].isin(u)] for s, u in UNSEEN.items()}
for s in UNSEEN:
    if len(keep[s]) != N_TRAIN[s]:
        raise RuntimeError(f"{s}: expected {N_TRAIN[s]} training images, found {len(keep[s])}")
if not (DATA / "scenes.done").is_file():
    (DATA / "images").mkdir(exist_ok=True)
    with zipfile.ZipFile(data_zip) as z:
        member = {m.lower().replace("\\", "/"): m for m in z.namelist()}
        for n in sorted(set().union(*[set(k["image"]) for k in keep.values()])):
            (DATA / "images" / n).write_bytes(z.read("images/" + n))
        cams = {}
        for line in io.TextIOWrapper(z.open(member["sparse/cameras.txt"]), "utf-8-sig"):
            f = line.split()
            if not f or f[0].startswith("#"):
                continue
            p = f[4:] if f[1] == "PINHOLE" else [f[4], *f[4:]]        # SIMPLE_PINHOLE: fx = fy = f
            if f[1] not in ("PINHOLE", "SIMPLE_PINHOLE") or len(p) != 4:
                raise RuntimeError(f"Unexpected camera line: {line[:80]}")
            cams[int(f[0])] = " ".join([f[0], "PINHOLE", f[2], f[3], *p])
        ids = {s: set(k["image_id"].astype(int)) for s, k in keep.items()}
        pts = {s: [] for s in UNSEEN}
        total = 0
        for line in io.TextIOWrapper(z.open(member["sparse/points3d.txt"]), "utf-8-sig"):
            f = line.split()
            if not f or f[0].startswith("#"):
                continue
            total += 1
            track = set(map(int, f[8::2]))
            for s in UNSEEN:
                if len(track & ids[s]) >= 2:
                    pts[s].append(f[1:7])
    for s, k in keep.items():
        sparse = DATA / s / "sparse/0"; sparse.mkdir(parents=True, exist_ok=True)
        link = DATA / s / "images"
        if not link.exists():
            link.symlink_to(DATA / "images")
        cols = ["image_id", "qw", "qx", "qy", "qz", "tx", "ty", "tz", "camera_id", "image"]
        with open(sparse / "images.txt", "w") as g:
            for r in k[cols].itertuples(index=False):
                g.write(" ".join(str(v) for v in r) + "\n\n")          # empty observation line: Kerbl does not use it
        (sparse / "cameras.txt").write_text("\n".join(cams[int(c)] for c in k["camera_id"]) + "\n")
        a = np.array(pts[s], dtype=np.float64)
        v = np.zeros(len(a), dtype=[(n, "f4") for n in ("x", "y", "z", "nx", "ny", "nz")] + [(n, "u1") for n in ("red", "green", "blue")])
        for i, n in enumerate(("x", "y", "z", "red", "green", "blue")):
            v[n] = a[:, i]
        PlyData([PlyElement.describe(v, "vertex")]).write(str(sparse / "points3D.ply"))
        say(f"{s}: unseen {UNSEEN[s]}, {len(k)} training images, {len(a):,} of {total:,} initial points")
    (DATA / "scenes.done").write_text("ok")

sys.path.insert(0, str(REPO))
from lpipsPyTorch.modules.lpips import LPIPS
LPIPS("vgg", "0.1")          # download the weights once, before the workers start
say("scenes and LPIPS weights ready")

# ---------------------------------------------------------------- 3. workers
TRAINER = r'''
# Runs the unmodified train.py. Training images are kept as uint8 so that two trainings fit in RAM;
# train.py still receives the same float values (uint8 / 255).
import runpy, sys
import torch
repo = sys.argv[1]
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
sys.argv = [repo + "/train.py"] + sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
'''
EVALUATOR = r'''
import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from PIL import Image
cfg, split, ply = json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], sys.argv[3]
sys.path.insert(0, cfg["repo"])
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render
from lpipsPyTorch.modules.lpips import LPIPS
from utils.loss_utils import ssim
from utils.graphics_utils import focal2fov, getProjectionMatrix
DEV, W, H, OUT, unseen = cfg["dev"], cfg["w"], cfg["h"], Path(cfg["out"]), cfg["unseen"][split]
FX = 0.853690 * W
fovx, fovy = focal2fov(FX, W), focal2fov(FX, H)
PROJ = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).to(DEV)
poses, GT = pd.read_csv(cfg["poses"]), np.load(cfg["gt"], mmap_mode="r")

def camera(r):
    w, x, y, z = np.array([r.qw, r.qx, r.qy, r.qz]) / np.linalg.norm([r.qw, r.qx, r.qy, r.qz])
    m = np.eye(4)
    m[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                 [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]
    m[:3, 3] = r.tx, r.ty, r.tz
    view = torch.tensor(m, dtype=torch.float32, device=DEV).transpose(0, 1)
    c = torch.tensor(-m[:3, :3].T @ m[:3, 3], dtype=torch.float32, device=DEV)
    return SimpleNamespace(FoVx=fovx, FoVy=fovy, image_width=W, image_height=H, world_view_transform=view,
                           full_proj_transform=view @ PROJ, camera_center=c, image_name=r.image)

model = GaussianModel(3)
model.load_ply(ply)
pipe = SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
bg, lpips = torch.zeros(3, device=DEV), LPIPS("vgg", "0.1").to(DEV).eval()
rows, shown = [], set()
with torch.no_grad():
    for k, r in enumerate(poses.itertuples()):
        role = "unseen" if r.group in unseen else "seen_val" if r.split == "val" else "train"
        if role == "train" and k % 9:
            continue
        img = render(camera(r), model, pipe, bg)["render"]
        ref = torch.from_numpy(np.array(GT[k])).to(DEV).permute(2, 0, 1).float() / 255
        q = {"split": split, "role": role, "image": r.image, "group": r.group,
             "PSNR": (-10 * torch.log10(torch.mean((img - ref) ** 2))).item()}
        if role != "train":
            q["SSIM"], q["LPIPS"] = ssim(img, ref).item(), lpips(img[None], ref[None]).item()
        rows.append(q)
        if role == "unseen" and r.split == "val" and r.group not in shown:
            shown.add(r.group)
            both = torch.cat([img.clamp(0, 1), ref], 2)
            Image.fromarray((both * 255).byte().permute(1, 2, 0).cpu().numpy()).save(OUT / f"{split}_{r.group}_render_vs_gt.jpg", quality=90)
pd.DataFrame(rows).to_csv(OUT / f"{split}_per_view.csv", index=False)
(OUT / f"{split}_done.json").write_text(json.dumps({"split": split, "gaussians": len(model._xyz)}))
'''
trainer, evaluator, cfg_file = DATA / "trainer.py", DATA / "evaluator.py", DATA / "cfg.json"
trainer.write_text(TRAINER, encoding="utf-8"); evaluator.write_text(EVALUATOR, encoding="utf-8")
shutil.copy(trainer, OUT); shutil.copy(evaluator, OUT)
cfg_file.write_text(json.dumps({"repo": str(REPO), "poses": str(TMP / "poses.csv"), "gt": str(gt_file), "out": str(OUT),
                                "dev": DEV, "w": W, "h": H, "unseen": UNSEEN}))

def ply_of(s):
    return MODELS / s / f"point_cloud/iteration_{ITERS}/point_cloud.ply"

def command(s, job):
    if job == "eval":
        return [sys.executable, str(evaluator), str(cfg_file), s, str(ply_of(s))]
    shutil.rmtree(MODELS / s, ignore_errors=True)                      # leftovers of an interrupted run
    return [sys.executable, str(trainer), str(REPO), "-s", str(DATA / s), "-m", str(MODELS / s),
            "--iterations", str(ITERS), "--resolution", str(W), "--data_device", "cpu", "--sh_degree", "3",
            "--lambda_dssim", "0.2", "--save_iterations", str(ITERS), "--test_iterations", "-1", "--disable_viewer"]

# ---------------------------------------------------------------- 4. run, one split per GPU
gpus = list(range(max(1, torch.cuda.device_count())))
todo = []
for s in UNSEEN:
    trained = OUT / f"{s}_trained.json"
    if not (trained.is_file() and ply_of(s).is_file()):
        todo.append((s, "train"))
    elif not (OUT / f"{s}_done.json").is_file():
        todo.append((s, "eval"))
say(f"{len(gpus)} GPU(s); jobs: {todo}")
if len(gpus) == 1 and len(todo) == 2:
    print("WARNING: one GPU only, so the two trainings run one after the other (about 5 hours).")
running, failed, shown = {}, [], {}
try:
    while todo or running:
        for g in gpus:
            if g not in running and todo:
                s, job = todo.pop(0)
                log = open(OUT / f"{s}_{job}.log", "w")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")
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
                    loss = re.findall(r"Loss=([\d.]+)", text[-4000:])
                    say(f"gpu{g} {s}: iter {it}/{ITERS}, loss {loss[-1] if loss else '?'}, "
                        f"{(time.time() - start) / it * (ITERS - it) / 60:.0f} min left")
            if code is None:
                continue
            log.close(); del running[g]
            if code != 0 or (job == "train" and not ply_of(s).is_file()):
                failed.append(f"{s} {job}")
                tail = "\n".join(text.replace("\r", "\n").splitlines()[-25:])
                print(f"\n{s} {job} FAILED (exit {code}). Last log lines:\n{tail}", flush=True)
                continue
            say(f"gpu{g} {s}: {job} done")
            if job == "train":
                (OUT / f"{s}_trained.json").write_text(json.dumps({"minutes": (time.time() - start) / 60, "sha256": sha(ply_of(s))}))
                todo.insert(0, (s, "eval"))
finally:
    for s, job, start, log, proc in running.values():
        proc.kill()
if failed:
    raise RuntimeError(f"Failed: {failed}. Send this output; finished splits are kept.")

# ---------------------------------------------------------------- 5. report
d = pd.concat([pd.read_csv(OUT / f"{s}_per_view.csv") for s in UNSEEN])
by_role = d.groupby(["split", "role"]).agg(views=("PSNR", "size"), PSNR=("PSNR", "mean"), SSIM=("SSIM", "mean"), LPIPS=("LPIPS", "mean"),
                                           worst=("PSNR", "min"), collapsed=("PSNR", lambda x: int((x < 18).sum())))
by_alt = d.groupby(["split", "role", "group"])["PSNR"].mean().unstack("group").reindex(columns=GROUPS)
by_role.to_csv(OUT / "E10_01_by_role.csv"); by_alt.to_csv(OUT / "E10_01_by_altitude.csv")
info = {s: {**json.loads((OUT / f"{s}_trained.json").read_text()), **json.loads((OUT / f"{s}_done.json").read_text())} for s in UNSEEN}
summary = {"experiment": "E10.01 Kerbl baselines with held-out altitudes", "unseen": UNSEEN, "models": info, "test_images_opened": 0,
           "sfm": "poses come from the shared SfM of all 827 images; initial points need two kept training images",
           "locked_recipe_for_E10_02": {"start": "excess, K=1000", "loops": 5000, "re_prune": "corridor, K=30, after 1000/2000/3000/4000",
                                        "final_prune": None, "lambda": 0.05, "min_sr": 1e-3}}
(OUT / "E10_01_summary.json").write_text(json.dumps(summary, indent=2))
archive = Path(shutil.make_archive(str(WORK / "4px_zeit_E10_01_results"), "zip", OUT))
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("\nKerbl 30K by role (collapsed = views below 18 dB)\n" + by_role.round(3).to_string())
print("\nPSNR by altitude\n" + by_alt.round(2).to_string())
print("\n" + pd.DataFrame(info).T[["gaussians", "minutes"]].to_string())
print("\nZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB")
print("MODELS:", MODELS)
say("E10.01 CELL DONE")
