"""Stage KITTI data: download and extract once, cache a tar on Drive, restore it later.

Keeps calib, labels, stereo images and Stereo 2015 GT; never downloads test splits or LiDAR.
"""
import argparse
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401
from get_splits import ensure_splits
from stereo3d.config import add_path_args, config_from_args

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **_):
        return x

OBJECT = "object/training"
STEREO = "stereo2015/training"
# zip key -> list of (regex on member name, destination prefix)
PLAN = {
    "calib": [(r"training/calib/(?P<id>\d{6})\.txt$", f"{OBJECT}/calib")],
    "label_2": [(r"training/label_2/(?P<id>\d{6})\.txt$", f"{OBJECT}/label_2")],
    "image_2": [(r"training/image_2/(?P<id>\d{6})\.png$", f"{OBJECT}/image_2")],
    "image_3": [(r"training/image_3/(?P<id>\d{6})\.png$", f"{OBJECT}/image_3")],
    "stereo2015": [
        (r"training/image_2/(?P<id>\d{6})_10\.png$", f"{STEREO}/image_2"),
        (r"training/image_3/(?P<id>\d{6})_10\.png$", f"{STEREO}/image_3"),
        (r"training/disp_occ_0/(?P<id>\d{6})_10\.png$", f"{STEREO}/disp_occ_0"),
        (r"training/disp_noc_0/(?P<id>\d{6})_10\.png$", f"{STEREO}/disp_noc_0"),
        (r"training/obj_map/(?P<id>\d{6})_10\.png$", f"{STEREO}/obj_map"),
    ],
}
EXPECTED = {f"{OBJECT}/calib": 7481, f"{OBJECT}/label_2": 7481, f"{OBJECT}/image_2": 7481,
            f"{STEREO}/image_2": 200, f"{STEREO}/image_3": 200,
            f"{STEREO}/disp_occ_0": 200, f"{STEREO}/disp_noc_0": 200,
            f"{STEREO}/obj_map": 200}
TAR_NAME = "kitti_stage.tar"


def sh(cmd):
    print("$", " ".join(map(str, cmd)))
    subprocess.run([str(c) for c in cmd], check=True)


def download(url, dest):
    if dest.exists():
        print(f"have {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    sh(["curl", "-L", "--fail", "--retry", "5", "-C", "-", "-o", part, url])
    part.rename(dest)


def extract(zip_path, data_root, key, keep_ids=None):
    rules = [(re.compile(rx), prefix) for rx, prefix in PLAN[key]]
    with zipfile.ZipFile(zip_path) as zf:
        todo = []
        for name in zf.namelist():
            for rx, prefix in rules:
                m = rx.search(name)
                if m and (keep_ids is None or m.group("id") in keep_ids):
                    todo.append((name, data_root / prefix / name.rsplit("/", 1)[1]))
                    break
        for name, dest in tqdm(todo, desc=f"extract {key}", mininterval=5):
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    return len(todo)


def verify(data_root, n_right):
    expected = dict(EXPECTED, **{f"{OBJECT}/image_3": n_right})
    ok = True
    for sub, n in expected.items():
        have = len(list((data_root / sub).glob("*"))) if (data_root / sub).exists() else 0
        flag = "ok" if have == n else "MISSING"
        ok &= have == n
        print(f"  {sub:32s} {have:5d} / {n:5d}  {flag}")
    return ok


def main():
    ap = add_path_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--refresh", action="store_true", help="ignore the Drive tar and rebuild")
    ap.add_argument("--keep-zips", action="store_true", help="do not delete zips after extraction")
    ap.add_argument("--zips-dir", default=None, help="use zips you already have (e.g. on Drive)")
    args = ap.parse_args()
    cfg = config_from_args(args)
    data_root, cache = cfg["data_root"], cfg["drive_cache"]
    _, val = ensure_splits()
    right_ids = None if cfg["right_images"] == "all" else set(val)
    n_right = 7481 if right_ids is None else len(right_ids)
    t0 = time.time()

    tar = cache / TAR_NAME if cache else None
    if tar and tar.exists() and not args.refresh:
        print(f"restoring {tar} ({tar.stat().st_size / 1e9:.1f} GB) -> {data_root}")
        data_root.parent.mkdir(parents=True, exist_ok=True)
        sh(["tar", "-xf", tar, "-C", data_root.parent])
    else:
        zips = cfg["zips_dir"] if args.zips_dir is None else Path(args.zips_dir).expanduser()
        zips.mkdir(parents=True, exist_ok=True)
        for key in ("calib", "label_2", "stereo2015", "image_2", "image_3"):
            z = zips / f"{key}.zip"
            download(cfg["urls"][key], z)
            n = extract(z, data_root, key, right_ids if key == "image_3" else None)
            print(f"{key}: {n} files")
            if not args.keep_zips and args.zips_dir is None:
                z.unlink()   # free VM disk before the next 12 GB download
        if tar:
            print(f"writing {tar} (one-time, lets later sessions skip the download)")
            cache.mkdir(parents=True, exist_ok=True)
            tmp = tar.with_suffix(".tar.part")
            sh(["tar", "-cf", tmp, "-C", data_root.parent, data_root.name])
            tmp.rename(tar)

    print(f"done in {(time.time() - t0) / 60:.1f} min. Contents of {data_root}:")
    if not verify(data_root, n_right):
        raise SystemExit("some files are missing; rerun with --refresh")


if __name__ == "__main__":
    main()
