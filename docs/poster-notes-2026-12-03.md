# Poster notes: what to present from the Dec 3 results

For the Monday poster. The results are in [interim-results-2026-12-03.md](interim-results-2026-12-03.md).

## The story in one line

> A low-cost MBot with no depth sensor can build a usable 3D map. Lidar scan matching fixes the
> poses (42° of drift removed), and fusion cuts the point cloud error from 24 cm to 6.4 cm.
> Monocular depth is now the limit.

## Suggested results panel

**Figure A: pose correction.** `outputs/room_run1_slam/compare.png`
- Left: every lidar scan drawn with wheel odometry, so the walls come out doubled and fanned.
  Right: the same scans with the lidar-corrected poses, so the walls are single lines and the
  path closes.
- Caption: *"Wheel odometry drifted 42° in heading over 8.8 min. 2D scan-to-map matching
  removes it: wall cells drop from 111,946 to 44,855."*
- This is the clearest visual on the poster. Use it large.

**Figure B: point cloud accuracy.** `outputs/room_run1_vitl/eval/comparison.png`
- Three panels show the same room cut at lidar height. Grey = lidar reference walls. Cloud
  points are coloured by their distance to the nearest wall:
  - green: within 5 cm
  - orange: 5–15 cm
  - red: more than 15 cm
- The last panel is the cumulative error. Higher and further left is better.
- Caption: *"Point cloud error at lidar height vs the lidar map. Median 24.0 cm (odometry) ->
  10.0 cm (lidar-corrected poses) -> 6.4 cm (+ TSDF fusion)."*
- If space is tight, crop it to the middle and third panels plus the curve.

**Table:** the four-column table from the interim results (median error, within 5 cm, within
15 cm, walls covered). Keep the "walls covered" column: it shows the trade-off honestly.

**Optional Figure C:** `outputs/room_run1_vitl/cloud_tsdf/topdown.png`, left half (the fused
cloud from above, in colour), as "what the robot's 3D map looks like". Or a screenshot of
`cloud_tsdf/mesh.ply` in MeshLab.

**Pipeline diagram** (draw it as boxes):

photos -> Depth Anything V2 -> per-frame calibration (lidar + floor) -> lidar scan matching
poses -> TSDF fusion -> DovSG export -> (next) Grounding DINO / SAM 2 / CLIP -> scene graph

## What we can claim

- Lidar scan matching removes odometry drift. This is measured, not only visible.
- Each step reduces cloud error, measured against the lidar map.
- The run is exported in DovSG's input format, with our poses. DovSG's own DROID-SLAM step is
  not needed.

## What not to claim

- **Not "accurate 3D reconstruction".** 47% of points within 5 cm is a start, not a finished
  map.
- **Not ground-truth accuracy.** The reference is the lidar map at one height, and depth was
  calibrated on the same lidar. Say "against the lidar map at 18 cm".
- **Not a scene graph yet**, unless the CAEN run finishes before Monday.

## Red in the figures: what to say if asked

- **In `comparison.png`, red is error:** points more than 15 cm from any lidar wall. They come
  from monocular depth at object edges (points smeared behind objects) and beyond 1.5 m.
  That's the known limitation and the next work item.
- **In `topdown.png` and `compare.png`, red is the lidar itself,** not an error.

## Likely questions

- **Why not DROID-SLAM like DovSG?** DovSG runs it with real RGB-D sensor depth. With
  network-predicted depth, a camera 7 cm above the floor and 5 frames per second, the 2D lidar
  gives more reliable metric poses.
- **Why is coverage only 11%?** Depth is used only up to 3 m, and fusion keeps only surfaces
  that about 3 frames agree on. We chose accuracy over coverage for now.
- **What's next?** The scene graph on CAEN, then better depth (lidar-based cleanup, UniDepth
  or Metric3D v2), then sharing maps and graphs between two robots.
