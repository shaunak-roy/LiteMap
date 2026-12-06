# Interim results: a DovSG scene graph from a low-cost MBot (updated Dec 5, 2026)

**Seen Through**, ROB 535 Fall 2026. Siddhartha Kundu, Arnav Yadavili, Shaunak Roy.
Scope, per proposal feedback: RQ1 / E0 (can DovSG's memory be rebuilt from a 2D lidar and one
camera, and how accurate is it?).

## Data

`room_run1`: one teleoperated run through a lab room, 2,413 photos at 5 Hz (8.8 min, 23 m), each
with the nearest 2D lidar scan and wheel-odometry pose. The camera is 7 cm above the floor; there
is no depth sensor.

## Method

1. **Depth:** Depth Anything V2 (metric, Hypersim, ViT-L) on every photo, corrected per frame
   with a monotone piecewise-linear fit in log depth. The fit is anchored on lidar points
   projected into the image and on floor pixels of known depth.
2. **Poses:** 2D lidar scan-to-map matching (Gauss-Newton on a distance field), with odometry
   as the starting guess. This replaces DovSG's DROID-SLAM, which needs sensor depth.
3. **Point cloud:** 416 keyframes; depth-edge filter, DovSG's per-frame outlier filter, then
   Open3D TSDF fusion.
4. **Scene graph:** DovSG's own pipeline, unmodified:
   - RAM tags, then Grounding DINO boxes, SAM 2 masks and CLIP features on every keyframe
   - detections merged across frames (DovSG Eq. 6: 0.5 spatial + 0.4 visual + 0.1 text ≥ 0.75;
     objects need at least 3 detections)
   - "on / inside / belong" relations rooted at the floor
   - Structure and part classes (wheel, tire, ceiling, pillar, beam) are dropped afterwards.
5. **Evaluation without ground truth:** the reference is the 2D lidar map drawn with the
   corrected poses, at lidar height (18 ± 5 cm).

## Results

**Poses and point cloud** (cloud cut at lidar height, scored by distance to the nearest lidar wall):

| Cloud | Median error | Within 5 cm | Walls covered |
|---|---|---|---|
| Wheel-odometry poses | 24.0 cm | 16% | 16% |
| Lidar-corrected poses | 10.0 cm | 34% | 25% |
| Lidar-corrected + TSDF fusion | **6.4 cm** | **47%** | 11% |

Odometry drifted 1.0 m and 42° in heading; scan matching removed it (wall cells 111,946 → 44,855).

**Scene graph:**
- **81 objects** on the floor, of 18 classes: bin 15, cabinet 12, cart 9, computer 8, chair 8,
  trash can 5, workbench 4, others ≤ 3.
- **11 object-on-object relations,** for example four cabinets on workbenches, a chair on a stool.
- **Lidar check:** 62 objects reach the lidar plane; **39 of them (63%)** have points within 5 cm
  of a lidar-measured surface.
- **Text queries by CLIP** (DovSG's grounding): the top result is the right kind of object for
  4 of 6 queries (office chair, black tool cabinet, trash can, workbench). Laptop and computer
  monitor fail.

Figures: `outputs/room_run1_slam/compare.png` (poses), `outputs/room_run1_vitl/eval/comparison.png`
(cloud accuracy), `outputs/room_run1_scene_graph/scene_graph.png` and `objects_topdown.png` (graph).

## Limitations

- **Objects are over-split and some labels are wrong.** One cabinet becomes several "bin" or
  "cabinet" objects, and the black tool cabinets are sometimes called "bunk bed". The cause is
  noisy monocular depth plus the camera's unusual 7 cm viewpoint.
- **Small objects are weak** (laptop, monitor).
- **No ground truth yet,** so there is no precision/recall or position error. The lidar check
  covers only objects that cross the lidar plane, and depth was calibrated on the same lidar.
- **One run, one room.** There is no loop closure in the pose correction.

## Next steps

1. **Ground truth for E0:** list the room's real objects with positions read off the lidar map
   or tape-measured, then report precision, recall and position error.
2. **Reduce over-splitting:** merge objects of the same class whose footprints overlap.
3. **Better depth** (UniDepth or Metric3D v2, lidar-based cleanup), scored with the same
   evaluation.
