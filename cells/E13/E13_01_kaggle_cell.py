# Cell E13.01 — SECOND SCENE: prepare UAVScenes AMtown03 (real UAV, one altitude, LiDAR available). No training.
# GPU T4 (x1 or x2) for feature extraction and matching. Internet: On. No setup cell and no Kaggle input is needed.
# Safe to rerun in the same session: finished steps are skipped.
#
# Data: UAVScenes (ICCV 2025), built on MARS-LVIG. Licence CC BY-NC-SA 4.0, academic use only; cite both.
# Why new SfM: the released camera file lists zero lens distortion, but the images are distorted
#   (epipolar error with the released poses grows from 0.3 px at the centre to 2.6 px at the border).
# Released poses are only used to choose image pairs and to set the metric scale.
import csv, hashlib, io, json, shutil, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

T0 = time.time()
WORK, TMP = Path("/kaggle/working"), Path("/tmp/e13_01")
SCENE = "AMtown03"
OUT = WORK / "uavscenes_AMtown03"
OUT.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
URL = "https://huggingface.co/datasets/sijieaaa/UAVScenes/resolve/main/interval5_CAM_LIDAR.zip"
STEP, FIRST, LAST = 2, 0, None            # every second key frame: about 12 m between images
WIDTH, NEIGHBOURS, MAX_DIST = 1600, 16, 90.0
UNIT = 20.589                             # metres per scene unit, same as 4px_zeit (Kerbl's near plane is a fixed 0.2 units)

def say(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)

try:
    import pycolmap
except ImportError:
    gpu = shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"pycolmap{'-cuda12' if gpu else ''}==4.2.1"], check=True)
    import pycolmap
DEVICE = pycolmap.Device.cuda if pycolmap.has_cuda else pycolmap.Device.cpu
say(f"pycolmap {pycolmap.__version__}, features on {DEVICE.name}")
if not pycolmap.has_cuda:
    print("WARNING: no GPU. Feature extraction alone may take more than an hour.")

# ---------------------------------------------------------------- 1. read only this scene from the 28.7 GB archive
class Remote(io.RawIOBase):
    """Read-only remote file with HTTP range requests."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(self.fetch(0, 0)[1].split("/")[1])
    def fetch(self, a, b):
        for attempt in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = r.read()
                    if r.status != 206 or len(data) != b - a + 1:
                        raise OSError("incomplete range")
                    return data, r.headers["Content-Range"]
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(3 * (attempt + 1))
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + off
        return self.pos
    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        buf[:n] = self.fetch(self.pos, self.pos + n - 1)[0]
        self.pos += n
        return n
def remote_zip():
    return zipfile.ZipFile(io.BufferedReader(Remote(URL), 1 << 20))

base = f"interval5_CAM_LIDAR/interval5_{SCENE}/"
if not (TMP / "poses.json").is_file():
    with remote_zip() as z:
        names = sorted(Path(n).name for n in z.namelist() if n.startswith(base + "interval5_CAM/") and n.endswith(".jpg"))
        (TMP / "names.json").write_text(json.dumps(names))
        (OUT / "rtk_positions_raw.csv").write_bytes(z.read(base + "rtk_positions_raw.csv"))
        (TMP / "poses.json").write_bytes(z.read(base + "sampleinfos_interpolated.json"))
info = {x["OriginalImageName"]: x for x in json.loads((TMP / "poses.json").read_text())}
names = [n for n in json.loads((TMP / "names.json").read_text()) if n in info]
C = np.array([np.array(info[n]["T4x4"])[:3, 3] for n in names])
level = np.abs(C[:, 2] - np.median(C[:, 2])) < 2.0                      # cruise only: no take-off and landing
names = [n for n, k in zip(names, level) if k][FIRST:LAST:STEP]
REF = {n: np.array(info[n]["T4x4"])[:3, 3] for n in names}              # released camera centres (metres)
raw = TMP / "raw"; raw.mkdir(exist_ok=True)
def download(part):
    with remote_zip() as z:
        for n in part:
            if not (raw / n).is_file():
                data = z.read(base + "interval5_CAM/" + n)              # CRC is checked by zipfile
                (raw / (n + ".part")).write_bytes(data); (raw / (n + ".part")).rename(raw / n)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(download, np.array_split(np.array(names), 4)))
say(f"{len(names)} images, {sum((raw / n).stat().st_size for n in names) / 2**30:.2f} GB")

# ---------------------------------------------------------------- 2. features, pairs from known positions, SfM
db, sfm = TMP / "db.db", TMP / "sfm"
K = np.array(info[names[0]]["P3x3"])
if not (TMP / "matched").is_file():
    db.unlink(missing_ok=True)
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "OPENCV"
    reader.camera_params = ",".join(f"{v:.6f}" for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2], 0, 0, 0, 0))
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = 1600
    ext.sift.max_num_features = 6000
    pycolmap.extract_features(db, raw, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                              extraction_options=ext, device=DEVICE)
    say("features ready")
    P = np.array([REF[n] for n in names])
    dist = np.linalg.norm(P[:, None] - P[None], axis=2)
    pairs = {tuple(sorted((i, int(j)))) for i in range(len(P)) for j in np.argsort(dist[i])[1:NEIGHBOURS + 1] if dist[i, j] < MAX_DIST}
    (TMP / "pairs.txt").write_text("\n".join(f"{names[i]} {names[j]}" for i, j in sorted(pairs)))
    pairing = pycolmap.ImportedPairingOptions(); pairing.match_list_path = str(TMP / "pairs.txt")
    pycolmap.match_image_pairs(db, pairing_options=pairing, device=DEVICE)
    (TMP / "matched").write_text("ok")
    say(f"{len(pairs)} pairs matched")
if not (sfm / "done").is_file():
    shutil.rmtree(sfm, ignore_errors=True); sfm.mkdir()
    opt = pycolmap.IncrementalPipelineOptions()
    opt.ba_refine_principal_point = False
    opt.random_seed = 0
    # flat scene seen from above: the default 16 degree start angle is kept, the final refinement also frees the principal point
    models = pycolmap.incremental_mapping(db, raw, sfm, options=opt)
    if not models:
        raise RuntimeError("SfM found no model")
    rec = max(models.values(), key=lambda r: r.num_reg_images())
    ba = pycolmap.BundleAdjustmentOptions(); ba.refine_principal_point = True
    pycolmap.bundle_adjustment(rec, ba)
    say(f"SfM: {len(models)} model(s), largest {rec.num_reg_images()} of {len(names)} images")

    # metric alignment to the released camera centres, then one scene unit = UNIT metres
    imgs = [im for im in rec.images.values() if im.has_pose]
    X = np.array([im.projection_center() for im in imgs]); Y = np.array([REF[im.name] for im in imgs])
    def similarity(X, Y):
        a, b = X - X.mean(0), Y - Y.mean(0)
        U, D, Vt = np.linalg.svd(b.T @ a)
        E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ E @ Vt
        s = (D * np.diag(E)).sum() / (a ** 2).sum()
        return s, R, Y.mean(0) - s * R @ X.mean(0)
    s, R, t = similarity(X, Y)
    err = np.linalg.norm(Y - (s * X @ R.T + t), axis=1)
    centre = Y.mean(0)
    rec.transform(pycolmap.Sim3d(s / UNIT, pycolmap.Rotation3d(R), (t - centre) / UNIT))
    (sfm / "final").mkdir(); rec.write(sfm / "final")
    cam = next(iter(rec.cameras.values()))
    stats = {"scene": SCENE, "images_used": len(names), "images_registered": len(imgs), "models": len(models),
             "points": len(rec.points3D), "reprojection_px": rec.compute_mean_reprojection_error(),
             "track_length": rec.compute_mean_track_length(), "camera": cam.model.name, "camera_params": list(map(float, cam.params)),
             "metres_per_unit": UNIT, "world_metres": "released UAVScenes frame = UNIT * x + centre", "centre": centre.tolist(),
             "centre_error_m": {"rms": float(np.sqrt((err ** 2).mean())), "median": float(np.median(err)), "max": float(err.max())}}
    (OUT / "sfm_stats.json").write_text(json.dumps(stats, indent=2))
    (sfm / "done").write_text("ok")
stats = json.loads((OUT / "sfm_stats.json").read_text())
say(f"SfM ready: {stats['points']:,} points, reprojection {stats['reprojection_px']:.2f} px, centre error RMS {stats['centre_error_m']['rms']:.2f} m")

# ---------------------------------------------------------------- 3. undistorted images and the split
# Kerbl's loader ignores cx and cy, and COLMAP's own undistortion keeps this lens 50 px off centre.
# The images are therefore resampled to a pinhole camera with equal focal lengths and a centred principal point.
import cv2
rec = pycolmap.Reconstruction(sfm / "final")
cam = next(iter(rec.cameras.values()))
fx, fy, cx, cy = cam.params[:4]
KS, DS = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1.0]]), np.array(cam.params[4:8])       # OpenCV counts from pixel centres
u, v = np.linspace(0, cam.width - 1, 200), np.linspace(0, cam.height - 1, 200)
ray = lambda x, y: cv2.undistortPoints(np.stack(np.broadcast_arrays(x, y), -1).reshape(-1, 1, 2).astype(np.float64), KS, DS)[:, 0]
half_x = min(-ray(0.0, v)[:, 0].max(), ray(cam.width - 1.0, v)[:, 0].min())
half_y = min(-ray(u, 0.0)[:, 1].max(), ray(u, cam.height - 1.0)[:, 1].min())
for shrink in np.arange(1.0, 0.8, -0.002):                              # largest centred frame without empty pixels
    F = WIDTH / 2 / (half_x * shrink)
    HEIGHT = int(half_y * shrink * F) * 2
    KN = np.array([[F, 0, WIDTH / 2 - 0.5], [0, F, HEIGHT / 2 - 0.5], [0, 0, 1.0]])
    mx, my = cv2.initUndistortRectifyMap(KS, DS, None, KN, (WIDTH, HEIGHT), cv2.CV_32FC1)
    if mx.min() >= 0 and my.min() >= 0 and mx.max() <= cam.width - 1 and my.max() <= cam.height - 1:
        break
else:
    raise RuntimeError("No valid undistorted frame")
imgs = sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name)
kept = [im.name for im in imgs]
dense = OUT / "colmap"
(dense / "images").mkdir(parents=True, exist_ok=True); (dense / "sparse/0").mkdir(parents=True, exist_ok=True)
if not (TMP / "undistorted").is_file():
    def warp(n):
        img = cv2.remap(cv2.imread(str(raw / n)), mx, my, cv2.INTER_CUBIC)
        if not cv2.imwrite(str(dense / "images" / n), img, [cv2.IMWRITE_JPEG_QUALITY, 97]):
            raise RuntimeError(f"Cannot write {n}")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(warp, kept))
    (dense / "sparse/0/cameras.txt").write_text(f"1 PINHOLE {WIDTH} {HEIGHT} {float(F)} {float(F)} {WIDTH / 2} {HEIGHT / 2}\n")
    with open(dense / "sparse/0/images.txt", "w") as f:
        for im in imgs:
            T = im.cam_from_world()
            x, y, z, w = T.rotation.quat
            f.write(" ".join(map(str, [im.image_id, w, x, y, z, *T.translation, 1, im.name])) + "\n\n")
    with open(dense / "sparse/0/points3D.txt", "w") as f:
        for i, q in rec.points3D.items():
            track = " ".join(f"{e.image_id} {e.point2D_idx}" for e in q.track.elements)
            f.write(" ".join(map(str, [i, *q.xyz, *q.color, q.error])) + f" {track}\n")
    (TMP / "undistorted").write_text("ok")
# Independent check of the new camera: 3D points projected with it against the undistorted feature positions.
res = []
for im in imgs[::7]:
    obs = [(q.xy, rec.points3D[q.point3D_id].xyz) for q in im.points2D if q.has_point3D()]
    xy, X = np.array([o[0] for o in obs]), np.array([o[1] for o in obs])
    m = im.cam_from_world().matrix(); Y = X @ m[:, :3].T + m[:, 3]
    seen = ray(xy[:, 0] - 0.5, xy[:, 1] - 0.5) * F
    res.append(np.linalg.norm(Y[:, :2] / Y[:, 2:] * F - seen, axis=1))
new_error = float(np.mean(np.concatenate(res)))
# Blocks of 10 consecutive images; every 7th block is val, another every 7th is test; one buffer image on both sides.
order = {n: i for i, n in enumerate(names)}
kind = lambda i: {3: "val", 6: "test"}.get(i // 10 % 7, "train")
rows = []
for n in kept:
    i = order[n]; k = kind(i)
    if k == "train" and any(kind(j) != "train" for j in (i - 1, i + 1) if 0 <= j < len(names)):
        k = "buffer"
    rows.append({"image": n, "order": i, "split": k})
with open(OUT / "split.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
count = {k: sum(r["split"] == k for r in rows) for k in ("train", "val", "test", "buffer")}

# ---------------------------------------------------------------- 4. checks and ZIP
checks = {"at least 97% of images registered": stats["images_registered"] >= 0.97 * len(names),
          "reprojection error below 1.5 px": stats["reprojection_px"] < 1.5,
          "camera centres within 2 m RMS of the released poses": stats["centre_error_m"]["rms"] < 2.0,
          "undistorted camera agrees with the SfM (below 1.5 px)": new_error < 1.5}
summary = {"experiment": "E13.01 AMtown03 preparation", **stats, "split": count, "undistorted_size": [WIDTH, HEIGHT], "undistorted_focal": float(F),
           "undistorted_reprojection_px": new_error, "checks": checks,
           "split_sha256": hashlib.sha256((OUT / "split.csv").read_bytes()).hexdigest(),
           "source": "UAVScenes / MARS-LVIG, CC BY-NC-SA 4.0, academic use only"}
(OUT / "E13_01_summary.json").write_text(json.dumps(summary, indent=2))
archive = Path(shutil.make_archive(str(WORK / "uavscenes_AMtown03_prepared"), "zip", OUT))
print("\nLens (fx, fy, cx, cy, k1, k2, p1, p2):", np.round(stats["camera_params"], 4).tolist())
print(f"Undistorted images: {WIDTH}x{HEIGHT}, focal {F:.2f}, reprojection {new_error:.2f} px | split: {count}")
print("SfM vs released camera centres (m):", {k: round(v, 2) for k, v in stats["centre_error_m"].items()})
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.0f} MiB | SHA256 {hashlib.sha256(archive.read_bytes()).hexdigest()}")
say("E13.01 CELL DONE" if all(checks.values()) else "E13.01 FINISHED WITH FAILED CHECKS: send this output before training")
