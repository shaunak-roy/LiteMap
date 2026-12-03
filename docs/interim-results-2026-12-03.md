# Interim results: 3D point cloud of a room from a low-cost MBot (Dec 3, 2026)

**Seen Through**, ROB 535 Fall 2026. Siddhartha Kundu, Arnav Yadavili, Shaunak Roy.

## Goal

Build the 3D input that DovSG-style scene graphs need (RGB + metric depth + camera pose per
frame) from an MBot that has only a 640x480 camera, a 2D lidar and wheel odometry, with no
depth sensor.

## Data

`room_run1`: one teleoperated run through a room, 2,413 photos at 5 Hz (8.8 min, 23 m), each
with the nearest lidar scan and odometry pose. The camera is 7 cm above the floor.

## Method

1. **Depth:** Depth Anything V2 (metric, Hypersim, ViT-L) on every photo, then corrected per
   frame with a monotone piecewise-linear fit in log depth, anchored on lidar points projected
   into the image and on floor pixels of known depth.
2. **Pose correction:** 2D lidar scan-to-map matching. Each scan is aligned to a distance
   field of all earlier accepted scans (Gauss-Newton on x, y, yaw with robust weights), with
   odometry used only as the starting guess.
3. **Fusion:** 416 keyframes (one per 5 cm or 5°). Depth-edge filter, DovSG's per-frame
   statistical outlier filter, then Open3D TSDF fusion. A surface is kept only where about 3
   or more frames agree.
4. **Evaluation:** there is no 3D ground truth, so the reference is the 2D lidar map drawn
   with the corrected poses. Each cloud is cut at lidar height (18 ± 5 cm), and every point is
   scored by its distance to the nearest lidar wall.

## Results

| Cloud | Median error | Within 5 cm | Within 15 cm | Walls covered |
|---|---|---|---|---|
| Wheel-odometry poses | 24.0 cm | 16% | 35% | 16% |
| Lidar-corrected poses | 10.0 cm | 34% | 63% | 25% |
| Lidar-corrected + TSDF fusion | **6.4 cm** | **47%** | **73%** | 11% |

- **Odometry drift was large:** up to 1.0 m in position and 42° in heading by the end of the
  run. Scan matching removed it: the corrected path returns to its start, and the walls drawn
  from all scans cover 60% fewer 2 cm cells (111,946 -> 44,855), so they come out as single
  lines instead of doubled ones.
- **Pose correction more than halves the cloud error** (24.0 -> 10.0 cm median).
- **TSDF fusion removes most of the remaining wrong points** (10.0 -> 6.4 cm) but keeps only
  surfaces several frames agree on, so wall coverage drops to 11%.

Figures (regenerate with the commands in the README):
`outputs/room_run1_slam/compare.png` (scans with odometry vs corrected poses) and
`outputs/room_run1_vitl/eval/comparison.png` (the three clouds vs the lidar reference, with
cumulative error curves).

## Limitations

- **Depth is the main error source now.** It comes from a single photo with a network trained
  on human-height cameras. Errors concentrate at object edges ("fans" of points behind
  objects) and beyond 1.5 m.
- **Coverage vs accuracy:** depth is used only up to 3 m, and fusion discards inconsistent
  surfaces.
- **The evaluation checks one height (the lidar plane) only,** and depth was calibrated on the
  same lidar, so it is not a fully independent test.
- **One run, one room.** There is no pose graph or loop closure; a longer run could still
  drift.

## Next steps

1. Run DovSG's perception and scene-graph steps on the exported frames (CAEN GPU). Objects are
   built from their own SAM masks and denoised separately, so the graph needs rough object
   positions more than a dense, perfect cloud.
2. Improve depth, scored with the same evaluation:
   - drop depth points that land behind walls the lidar saw
   - allow walls beyond 3 m in the TSDF
   - try depth models that take the camera intrinsics (UniDepth, Metric3D v2)
3. Then the multi-robot part: place objects on the 2D lidar map, use the AprilTag shared
   frame, and merge maps and graphs across both robots.
