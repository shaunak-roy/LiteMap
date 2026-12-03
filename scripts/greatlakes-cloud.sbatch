#!/bin/bash
# UMich Great Lakes (ARC) GPU job: one recorded run -> calibrated metric depth -> 3D point cloud.
#
# Runs, on a GPU node:
#   1. scripts/setup-rgbd.sh   installs uv / Python 3.12 / PyTorch, Depth Anything V2 depth for
#                              every photo, per-frame lidar + floor calibration (resumable)
#   2. multi_sg.depth.calibrate  held-out calibration error table (the calibration gate check)
#   3. multi_sg.cloud.build      odometry-pose point cloud + topdown.png drift check
#
# Usage, from the root of a clone of this repo on Great Lakes:
#   sbatch --account=<your_slurm_account> scripts/greatlakes-cloud.sbatch room_run1
#   sbatch --account=<acct> scripts/greatlakes-cloud.sbatch work/room_run1.zip   # zip you copied over
#   ENCODER=vits sbatch --account=<acct> scripts/greatlakes-cloud.sbatch room_run1
# "room_run1" alone downloads the zip from the repo's "data" release. `my_accounts` on a login
# node lists your accounts. Watch with `squeue --me`; the log is slurm-multisg-cloud-<jobid>.out.
#
# Results land in outputs/<run>_<encoder>/ (depth_mm/, calibrated/, calib/, cloud/). Copy the
# cloud back to look at it:
#   scp -r greatlakes.arc-ts.umich.edu:<repo>/outputs/room_run1_vitl/cloud .
#
# Notes
# - Partition spgpu (A40). Avoid the `gpu` partition (V100): the CUDA 13 PyTorch build that
#   setup-rgbd picks for a new driver has no V100 (Volta) support.
# - setup-rgbd.sh uses `uv add`, which can edit pyproject.toml / uv.lock in this clone. Discard
#   that with `git checkout pyproject.toml uv.lock` before pulling.
# - Compute nodes need internet for the first run (uv, PyTorch, model weights). Later runs
#   reuse what is in ~/.cache/uv, .venv and work/checkpoints.
#
#SBATCH --job-name=multisg-cloud
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f pyproject.toml && -f scripts/setup-rgbd.sh ]] || {
    echo "Submit this from the root of the MultiSG repo (got $PWD)."
    exit 1
}
export PATH="$HOME/.local/bin:$PATH"
export ENCODER="${ENCODER:-vitl}"
RUN="${1:-room_run1}"

echo "== $(date)  host $(hostname)  job ${SLURM_JOB_ID:-local}  run $RUN  encoder $ENCODER"
nvidia-smi -L || true

# 1. depth + calibration
bash scripts/setup-rgbd.sh "$RUN"

# find the unpacked run folder the same way setup-rgbd.sh does
if [[ -d "$RUN" ]]; then
    RUN_DIR="$(dirname "$(find "$RUN" -maxdepth 2 -name frames.csv -print -quit)")"
else
    NAME="$(basename "${RUN%.zip}")"
    RUN_DIR="$(dirname "$(find "work/data/$NAME" -maxdepth 3 -name frames.csv -print -quit)")"
fi
[[ -f "$RUN_DIR/frames.csv" ]] || { echo "Could not find the unpacked run for $RUN"; exit 1; }
OUT="outputs/$(basename "$RUN_DIR")_${ENCODER}"
PY=.venv/bin/python3

# 2. calibration gate numbers: held-out error per method (reference for ViT-L on room_run1:
#    ~2.4% under 1.5 m, ~1.2% on the floor, ~11% overall)
echo "== calibration check"
"$PY" -m multi_sg.depth.calibrate --run "$RUN_DIR" --depth "$OUT/depth_mm" --every 5

# 3. point cloud
echo "== point cloud"
"$PY" -m multi_sg.cloud.build --run "$RUN_DIR" --depth "$OUT"

echo "== done $(date)"
echo "Cloud: $PWD/$OUT/cloud/   (cloud.ply, topdown.png, keyframes.csv, summary.json)"
