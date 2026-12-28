# Cell E8.01 — RQ1: spectral band and near-field diagnostics
# CPU only | validation only | no rendering | no training | no test images
# Input: Kaggle dataset 4px-zeit-e0-e1-models. Internet: On. Accelerator: None.
import hashlib, json, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
RAW = "https://raw.githubusercontent.com/ThaoTo2806/3DGSQ1_Ipr28"
FILES = {
    "diagnose_band.py": (f"{RAW}/d04f2b4/tools/diagnose_band.py",
        "4b43fa25b1a1ec11faa8c742a9d533e0d2ce9309a7de6ac510eeaef2cb047bb6"),
    "4px_zeit_E2_results_v1.zip": (f"{RAW}/9eeb9a6/cells/4px_zeit_E2_results_v1.zip",
        "7b72550f020059da12afbf37f62bdf6da7ac682e7b29ce8bfc641a5d27b5f80f"),
}
start = time.time()
src = WORK / "tools_e8"; src.mkdir(parents=True, exist_ok=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for name, (url, expected) in FILES.items():
    path = src / name
    if not path.is_file() or sha(path) != expected:
        urllib.request.urlretrieve(url, path)
    if sha(path) != expected:
        raise RuntimeError(f"SHA256 mismatch: {name}")
    print("SHA256 PASS:", name)

wanted = ("E2_04b_full_contributions.csv", "E2_01a_train_val_poses.csv")
with zipfile.ZipFile(src / "4px_zeit_E2_results_v1.zip") as z:
    for name in wanted:
        member = [m for m in z.namelist() if m.endswith("/" + name)]
        if len(member) != 1:
            raise RuntimeError(f"Expected one {name}, found {member}")
        (src / name).write_bytes(z.read(member[0]))

# Only the 4px_zeit model: a CharmLH 30K model may be attached to the same session.
plys = [p for p in INPUT.rglob("point_cloud.ply")
        if "iteration_30000" in p.parts and "4px" in str(p).lower()]
if len(plys) != 1:
    raise RuntimeError(f"Need exactly one 4px_zeit 30K PLY. Found: {plys}")
print("PLY:", plys[0], f"| {plys[0].stat().st_size:,} bytes")

out = WORK / "3dgs_research/4px_zeit/E8/E8_01_band_diagnostic"

def run(*args):
    cmd = [sys.executable, "-u", str(src / "diagnose_band.py"), *map(str, args)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
    if p.returncode:
        raise RuntimeError(f"diagnose_band.py failed with exit code {p.returncode}")

run("--selftest")
run("--ply", plys[0], "--labels", src / wanted[0], "--poses", src / wanted[1],
    "--out", out, "--bootstrap", 2000)

archive = Path(shutil.make_archive(str(WORK / "4px_zeit_E8_01_results"), "zip", out))
Path(str(archive) + ".sha256").write_text(f"{sha(archive)}  {archive.name}\n")
summary = json.loads((out / "E8_01_summary.json").read_text())
print("\nWARN/FAIL checks:", [k for k, v in summary["checks"].items() if not v] or "none")
print("VERDICT:", summary["verdict"])
print("ZIP:", archive, f"| {archive.stat().st_size / 2**20:.1f} MiB")
print(f"Total: {(time.time() - start) / 60:.1f} minutes")
print("E8.01 CELL DONE")
