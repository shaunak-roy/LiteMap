---
name: calibration-gate
description: Gate check that camera intrinsics, sensor mounting and per-frame depth calibration are valid before any downstream MultiSG step (DovSG export, 3D fusion, scene graph, reported numbers). Use before exporting or fusing depth, after recalibrating or editing config/mbot_mount.yaml, and whenever depth or point clouds look wrong.
---

# Calibration gate

Downstream stages (DovSG export, instance fusion, scene graph) silently inherit any calibration error. Run every check below and report PASS / FAIL / PROVISIONAL for each. Do not proceed downstream on a FAIL without the user's explicit OK.

## 1. Intrinsics agree

- `fx, fy, cx, cy` in `config/mbot_mount.yaml` (`intrinsics:`) must equal the values in `config/camera_calibration.yaml`. They are copied by hand, so they drift.
- Current reference: fx=554.3148, fy=555.9327, cx=312.1483, cy=264.0024, 640x480, RMS 0.88 px.
- Note: `camera_calibration.yaml` has distortion coefficients but the depth code assumes none. Flag this if the task exports to DovSG (`metadata.json` has `dist_coef`).

## 2. Mounting values

- Read `config/mbot_mount.yaml`. Known status:
  - camera `pitch_deg: -1.0`: **PROVISIONAL** (derived from one frame).
  - lidar `x`, `y` = 0: **PROVISIONAL** (assumed, not measured).
  - lidar `yaw_deg: 180`, `flip: false`: fitted, OK unless the lidar was remounted.
  - camera z = 0.06975 m, lidar z = 0.1835 m: tape-measured Nov 12.
- If anything else was changed, check the git diff of that file and why.

## 3. Lidar lines up with the photo

- `python3 -m multi_sg.tools.overlay --run <run folder>` (in `.venv`).
- PASS only if the lidar dots sit on walls, box faces and furniture bases at about lidar height, across several frames including turns. Look at the images; do not infer from exit code.

## 4. Per-frame depth calibration

- `python3 -m multi_sg.depth.calibrate --run <run> --depth outputs/<run>_<encoder>/depth_mm`
- Compare held-out (30%) errors to the reference for ViT-L on `room_run1`: **2.4% under 1.5 m, 1.2% on the floor, ~11% overall**.
- FAIL if near-range or floor error is clearly worse than reference (e.g. > 2×) without an explanation (different encoder, new room).
- Check that the fit stays monotone and how many frames fell back or were skipped (turning frames are expected to be skipped).

## 5. Ground truth, if present

- If `gt.csv` (tape-measured `frame, u, v, true_Z_m`) exists for the run, score calibrated depth against it and report mean absolute and % error.

## Output

A short table: check, status, evidence (command + the key number or observation). End with an overall GATE: PASS / PASS WITH PROVISIONAL VALUES / FAIL. Log it with the experiment-log skill if numbers were produced.
