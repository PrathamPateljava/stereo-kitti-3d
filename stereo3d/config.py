"""Config loading. Paths depend on whether we run on Colab or locally."""
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
IN_COLAB = Path("/content").exists()
SPLITS_DIR = REPO_ROOT / "splits"


def _resolve(p):
    if p is None:
        return None
    p = Path(p).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def load_config(path=None, data_root=None, output_root=None):
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    cfg = yaml.safe_load(path.read_text())
    env = cfg.pop("colab" if IN_COLAB else "local")
    cfg.pop("local" if IN_COLAB else "colab", None)
    cfg.update(env)
    if data_root:
        cfg["data_root"] = data_root
    if output_root:
        cfg["output_root"] = output_root
    for key in ("data_root", "zips_dir", "output_root", "drive_cache"):
        cfg[key] = _resolve(cfg.get(key))
    return cfg


def object_dir(cfg):
    """KITTI 3D Object training split root (image_2, image_3, calib, label_2)."""
    return cfg["data_root"] / "object" / "training"


def stereo2015_dir(cfg):
    return cfg["data_root"] / "stereo2015" / "training"


def add_path_args(parser):
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--data-root", default=None, help="override data_root")
    parser.add_argument("--output-root", default=None, help="override output_root")
    return parser


def config_from_args(args):
    return load_config(args.config, args.data_root, args.output_root)
