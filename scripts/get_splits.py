"""Download the standard KITTI train/val split (Chen et al., 3DOP) into splits/.
Commit the two files afterwards so later runs never need the network for this."""
import urllib.request

import _bootstrap  # noqa: F401
from stereo3d.config import SPLITS_DIR

SOURCES = [
    "https://raw.githubusercontent.com/open-mmlab/OpenPCDet/master/data/kitti/ImageSets/{}.txt",
    "https://raw.githubusercontent.com/charlesq34/frustum-pointnets/master/kitti/image_sets/{}.txt",
]
EXPECTED = {"train": 3712, "val": 3769}


def fetch(name):
    for src in SOURCES:
        try:
            with urllib.request.urlopen(src.format(name), timeout=30) as r:
                ids = [l.strip() for l in r.read().decode().splitlines() if l.strip()]
            if len(ids) == EXPECTED[name]:
                return ids
            print(f"  {src.format(name)}: {len(ids)} ids, expected {EXPECTED[name]}; trying next source")
        except Exception as e:  # network or 404
            print(f"  {src.format(name)}: {e}")
    raise RuntimeError(f"could not get a valid {name} split")


def ensure_splits():
    SPLITS_DIR.mkdir(exist_ok=True)
    for name, n in EXPECTED.items():
        path = SPLITS_DIR / f"{name}.txt"
        if path.exists() and len(path.read_text().split()) == n:
            continue
        ids = fetch(name)
        path.write_text("\n".join(ids) + "\n")
        print(f"wrote {path} ({len(ids)} ids)")
    train = set((SPLITS_DIR / "train.txt").read_text().split())
    val = set((SPLITS_DIR / "val.txt").read_text().split())
    assert not train & val, "train and val overlap"
    return sorted(train), sorted(val)


if __name__ == "__main__":
    tr, va = ensure_splits()
    print(f"splits ready: train {len(tr)}, val {len(va)}")
