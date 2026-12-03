---
name: frames-and-time-audit
description: Audit MultiSG code and data for coordinate-frame, transform-direction, units and timestamp mistakes. Use when writing or reviewing anything that touches poses, T_a_b transforms, lidar/camera projection, depth back-projection, odometry, timestamps, scan-to-photo matching, or export to DovSG.
---

# Frames and time audit

Most silent bugs in this project are a wrong frame, an inverted transform, or a stale timestamp. Check every item that the code under review touches; quote the line that proves each answer.

## Frame conventions (from `src/multi_sg/data.py` and `config/mbot_mount.yaml`)

| Frame | Definition |
|---|---|
| `world` | odometry frame, z up |
| `robot` | x forward, y left, z up; origin on the floor between the wheels (the point odom tracks) |
| `cam` | OpenCV optical frame: x right, y down, z forward |
| lidar | angle 0 points **backwards** (`yaw_deg: 180`), not mirrored (`flip: false`) |

- `T_a_b` maps points **in frame b into frame a**. `T_world_cam = T_world_robot @ T_robot_cam`. Check every multiplication order and every `inv()`.
- Depth is **Z along the optical axis**, not Euclidean range. Back-projection: `X = (u - cx) Z / fx`, `Y = (v - cy) Z / fy`.
- Images are already rotated 180° by `camera_ros`; do not rotate again.
- Units: metres and radians in code; mount config uses degrees (`*_deg`); depth PNGs are uint16 **millimetres**, 0 = invalid.
- Mount pitch sign: positive = looking DOWN. Yaw: positive = turned LEFT.

## Time

- `frames.csv` columns: `i, t, file, x, y, yaw, scan_dt`. Pose is the odom sample nearest in time to the photo; the scan is the nearest scan, `scan_dt` apart (usually 0.17–0.25 s).
- Robot motion between photo and scan must be compensated when projecting lidar into a photo.
- Frames where |yaw change| over `scan_dt` > 1° are flagged `f.turning`; their lidar must not be used for calibration.
- Check that all timestamps compared come from the same clock (ROS time on the Pi) and the same units (s vs ns).

## DovSG export boundary (open questions; verify, never assume)

- Are `point/*.npy` camera-frame or world-frame, and in what units?
- Is `poses/*.txt` camera-to-world or world-to-camera?
- Which axis is up for DovSG (`transform_pose_with_floor`)? Our world is already z-up.
- Undistort photos first or not?
Answer from DovSG's own `dovsg/scripts/realsense_recorder.py` and `pose_estimation.py` in `third_party/DovSG`, citing the lines.

## How to verify, not just read

- Round-trip test: project a known 3D point to pixels and back; the error should be ~0.
- Overlay test: `python3 -m multi_sg.tools.overlay --run <run>`, lidar dots must land on the right surfaces.
- Consistency test: the same wall seen from two poses should land at the same world coordinates (a doubled wall means drift or a wrong transform).

Report each finding as: file:line, the convention it breaks, and a concrete failing example.
