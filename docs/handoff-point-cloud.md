# Handoff: run the MultiSG point cloud on a friend's GPU laptop

> **Dec 3, 2026:** this handoff is done (the cloud was run on real data). Current state and next steps: README "Progress log".

## Goal of the next session

Run the new odometry-based point cloud builder (`multi_sg.cloud.build`) on **real data**
(`room_run1`) on a friend's laptop that has a strong NVIDIA GPU and enough disk. The original
laptop (RTX 3050 Ti 4 GB, ~8 GB free disk) can't hold GPU PyTorch + Depth Anything ViT-L +
outputs (~9 GB), so depth was never produced there.

Then look at the result and decide whether odometry poses are good enough or SLAM is needed.

## Where things stand

- Repo: MultiSG, branch `test` (tracks `origin/test`), last commit `978c534`.
- **The point cloud work is NOT committed or pushed.** The friend's laptop won't have it
  until it is. Uncommitted:
  - `src/multi_sg/cloud/__init__.py`, `backproject.py`, `build.py`: the builder
  - `scripts/greatlakes-cloud.sbatch`: Slurm job for UMich Great Lakes (alternative route,
    not needed on the friend's laptop)
  - `README.md`: new "Point cloud (multi_sg.cloud)" section, layout and status rows, and a
    SLAM reminder in "Roadmap → 2. Accuracy we still need"
  - `.gitignore`: `room_run1/`, `room_run1.zip`, `slurm-*.out`
  - `docs/handoff-point-cloud.md` (this file) and `tests/synth_cloud_test.py`
  First step: ask the user whether to commit + push to `test` (follow the repo-hygiene skill),
  or to copy the files over by hand. Don't commit without asking.
- **How the builder works, its options and outputs:** see README "Point cloud
  (multi_sg.cloud)" and the docstrings in `src/multi_sg/cloud/build.py` and `backproject.py`.
  Not repeated here.
- **Run data:** `work/room_run1.zip` on the original laptop (~178 MB, git-ignored). It is
  also downloadable by name from the repo's GitHub release `data`, which is what
  `scripts/setup-rgbd.sh room_run1` does.
- **Verified so far (synthetic only):** `tests/synth_cloud_test.py` builds a fake
  room, renders exact depth + lidar from known odometry poses and runs the real builder.
  Results: exact depth → every point within 0.3 mm of the true surface (transforms are
  correct). Edge-blurred depth → the edge filter cuts voxels >5 cm off a surface from 4.8% to
  1.5%. Widening the filtered edge band by 1–4 px barely helped, so it was left out. Run it
  from the repo root with the repo's `.venv` active (it needs no GPU or PyTorch):
  `python3 tests/synth_cloud_test.py <empty output dir>` (exact depth) and
  `python3 tests/synth_cloud_test.py <another empty dir> blur` (edge-blurred depth).
  Running it first is a quick way to confirm the new machine's setup works.

## Steps on the friend's laptop

1. Clone with submodules (README "Getting the code"), check out `test`, and get the
   uncommitted files (see above).
2. Depth + per-frame calibration, one command (installs uv, Python 3.12 and the PyTorch build
   matching the NVIDIA driver, then downloads ViT-L weights):
   - Linux/macOS: `scripts/setup-rgbd.sh room_run1` (or a local path to `room_run1.zip`)
   - Windows: `powershell -ExecutionPolicy Bypass -File .\scripts\setup-rgbd.ps1 room_run1`
   Output: `outputs/room_run1_vitl/{depth_mm, calibrated/depth_mm, calibrated/calib_params.csv}`.
   Budget about 10 GB of disk. `uv add` in the setup script may edit `pyproject.toml` /
   `uv.lock`. Don't commit that churn.
3. Calibration gate numbers (held-out error table):
   `python3 -m multi_sg.depth.calibrate --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl/depth_mm --every 5`
   Reference for ViT-L on room_run1: ~2.4% under 1.5 m, ~1.2% on the floor, ~11% overall.
4. Build the cloud:
   `python3 -m multi_sg.cloud.build --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl`
   (with the repo's `.venv` active; on Windows, `.venv\Scripts\python -m ...`).
   Output: `outputs/room_run1_vitl/cloud/{cloud.ply, topdown.png, keyframes.csv, summary.json}`.
5. Inspect `topdown.png` (read the image) and `summary.json`:
   - Right panel: grey cloud walls should sit under the red lidar. Walls seen from different
     parts of the path should coincide.
   - `floor_z_mode_m` should be about 0. `voxels_kept_frac` and `pixels_kept_frac` show how
     much the filters removed.
   - Open `cloud.ply` in CloudCompare or MeshLab for a 3D look (flying-pixel streaks
     behind objects, a flat floor, straight walls).
6. Tune only if needed: `--zmax`, `--edge`, `--voxel`, `--min-frames`, `--keep-turning`.
   Use `--max-frames 50` for quick iterations.

## Decisions already made (don't re-litigate)

- **Odometry poses first, no SLAM.** The user asked to be reminded: if `topdown.png` shows
  doubled or smeared walls (odometry drift), propose pose refinement next. Start with 2D lidar
  scan matching (ICP or slam_toolbox, **not ROB 550 assignment code**); use
  DROID-SLAM/ORB-SLAM3 only if that isn't enough. Also recorded in README roadmap.
- Lens distortion is ignored for now, consistent with the depth calibration. It shifts
  pixels 4.5–9.6 px at the corners and ~0 at the centre, and the coefficients look poorly
  constrained (small 3×5 board).
- The DovSG export (`export_dovsg.py`: `rgb/ point/ mask/ poses/ metadata.json`) comes
  **after** the cloud looks right. Conventions were verified from DovSG's code: `point/` is
  the camera optical frame in metres; `poses/` is camera-to-world (= our `T_world_cam`,
  `view_dataset.py:148`); DovSG's world is z-up with the floor at z = 0 (same as our odom
  frame), so DovSG's DROID-SLAM and `transform_pose_with_floor` steps can be skipped.

## Open items / risks

- Calibration gate not passed yet: camera `pitch_deg` (-1°) and lidar x/y = 0 are
  provisional in `config/mbot_mount.yaml`, and the lidar-on-photo `overlay` check
  (`python3 -m multi_sg.tools.overlay --run <run>`) needs to be looked at.
- Real Depth Anything edge artifacts may differ from the synthetic blur. Check the residual
  smear behind objects.
- The user's preference is to always write commands as `python3 ...`.

## Suggested skills for the next agent

- `calibration-gate`: before trusting or reporting the cloud (overlay + held-out errors).
- `frames-and-time-audit`: if the cloud looks wrong (doubled walls vs a transform bug).
- `repo-hygiene`: before committing/pushing the cloud code, and to keep data and lock churn out.
- `experiment-log`: record the room_run1 cloud run (parameters, summary.json numbers).
- `systematic-debugging`: if setup or the build fails on the new machine.
- `535-550-separation`: if pose refinement / SLAM work starts.
- `verification-before-completion`: before claiming the cloud is good.
