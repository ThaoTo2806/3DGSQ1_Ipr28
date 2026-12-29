# Cell DATA.01 — PUT THE 4px_zeit IMAGES IN PLACE WITHOUT GOOGLE DRIVE (Drive blocks a file after too many downloads)
# Run once per session, before any E cell. No GPU needed. The E cells then find the file and skip their own download.
# Source, in this order: a Kaggle input that holds the 4px_zeit ZIP or its extracted files, else a fresh Drive copy (DRIVE_ID).
import os, subprocess, sys, zipfile
from pathlib import Path

DRIVE_ID = ""          # only if no Kaggle input is used: ID of your own copy of the ZIP, shared as "Anyone with the link"

INPUT, WORK, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/data01")
TARGET, N_IMAGES = WORK / "3dgs_data/4px_zeit_drive.zip", 827
TARGET.parent.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)

def problem(path):
    """None if the ZIP has all images and the SfM text files where the E cells look for them."""
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            images = [n for n in names if n.startswith("images/") and n.lower().endswith((".jpg", ".jpeg", ".png"))]
            lower = {n.lower() for n in names}
            if len(images) != N_IMAGES:
                return f"{len(images)} images, expected {N_IMAGES}"
            if not {"sparse/cameras.txt", "sparse/points3d.txt"} <= lower:
                return "sparse/cameras.txt or sparse/points3D.txt missing"
            if min(z.getinfo(n).file_size for n in images) == 0:
                return "an image file is empty"
    except (zipfile.BadZipFile, OSError) as e:
        return f"{type(e).__name__}: {e}"

def place(path):
    if TARGET.is_symlink() or TARGET.exists():
        TARGET.unlink()
    TARGET.symlink_to(path)                                  # a link: uses no space in /kaggle/working

def from_input():
    for p in sorted(INPUT.rglob("*.zip")):
        if p.stat().st_size > 2**28 and (why := problem(p)) is None:
            return p
    for cameras in INPUT.rglob("cameras.txt"):               # Kaggle extracts an uploaded ZIP by itself
        root = cameras.parent.parent
        if cameras.parent.name != "sparse" or not (root / "images").is_dir():
            continue
        files = sorted(p for d in ("images", "sparse") for p in (root / d).rglob("*") if p.is_file())
        if sum(p.suffix.lower() in (".jpg", ".jpeg", ".png") for p in files) != N_IMAGES:
            continue
        print(f"Packing {len(files)} files from {root} into /tmp ...", flush=True)
        out = TMP / "4px_zeit_packed.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            for p in files:
                z.write(p, p.relative_to(root).as_posix())
        return out

if TARGET.is_file() and problem(TARGET) is None:
    print("Already in place, nothing to do.")
else:
    source = from_input()
    if source is None and DRIVE_ID:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
        source = TMP / "4px_zeit_copy.zip"
        gdown.download(id=DRIVE_ID, output=str(source), quiet=True)
    if source is None:
        raise RuntimeError("No 4px_zeit data found: add the 4px_zeit dataset as input, or fill in DRIVE_ID.")
    if why := problem(source):
        raise RuntimeError(f"{source}: {why}")
    place(source)
size = os.stat(TARGET).st_size
if problem(TARGET):
    raise RuntimeError(problem(TARGET))
print(f"DATA READY: {TARGET} | {size / 2**30:.2f} GiB, {size} bytes | {N_IMAGES} images")
