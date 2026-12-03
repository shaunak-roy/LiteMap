"""Repository locations, defined once. Import these instead of building paths from __file__.

Standard library only, so the perception scripts can import it from the DovSG venv too.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

CONFIG = REPO / "config"
MOUNT_YAML = CONFIG / "mbot_mount.yaml"              # camera/lidar mounting + intrinsics
CAMERA_CALIB_YAML = CONFIG / "camera_calibration.yaml"  # checkerboard result: K + distortion
CAMERA_CALIB_NPZ = CONFIG / "camera_calibration.npz"    # same, as numpy arrays

WORK = REPO / "work"          # downloads: models, checkpoints, run zips (git-ignored)
OUTPUTS = REPO / "outputs"    # generated results (git-ignored)
CHECKPOINTS = WORK / "checkpoints"
DEPTH_ANYTHING_REPO = WORK / "Depth-Anything-V2"
CALIB_IMAGES = WORK / "calib_images"

DOVSG_ROOT = REPO / "third_party" / "DovSG"
