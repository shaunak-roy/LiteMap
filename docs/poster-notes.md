# Poster notes (updated Dec 5, 2026)

For the poster, printed Sunday afternoon. The numbers are in [interim-results.md](interim-results.md);
how they were made is in `experiments/LOG.md` (E001–E004).

## The story in one line

> DovSG's open-vocabulary scene graph, rebuilt on a low-cost MBot with no depth sensor: 2D lidar
> fixes the poses, monocular depth gives the 3D, and DovSG's own pipeline finds 81 objects and
> their relations. It works end to end; depth quality is the limit.

## Panels and figures

1. **Problem / RQ1.** DovSG needs RGB-D and accurate poses. We have one camera, a 2D lidar and
   wheel odometry.

2. **Pipeline diagram** (draw as boxes):

   photos -> Depth Anything V2 -> per-frame calibration (lidar + floor) -> lidar scan matching
   (poses) -> TSDF fusion -> DovSG: RAM -> Grounding DINO -> SAM 2 -> CLIP -> merge across
   frames -> scene graph

   Mark which boxes are ours (calibration, scan matching, fusion, export) and which are DovSG's.

3. **Poses:** `outputs/room_run1_slam/compare.png`
   - Left: lidar scans with wheel odometry, walls doubled. Right: the same scans with corrected
     poses, walls single.
   - Caption: *"Odometry drifted 42° over 8.8 min; 2D scan-to-map matching removes it."*

4. **Point cloud accuracy:** `outputs/room_run1_vitl/eval/comparison.png` plus the table.
   - Legend: grey = lidar walls; points are coloured green ≤ 5 cm, orange 5–15 cm, red > 15 cm
     from the nearest wall.
   - Caption: *"Median error at lidar height: 24.0 cm (odometry) -> 10.0 cm (lidar poses) ->
     6.4 cm (+ TSDF)."*
   - Optionally use the left half of `outputs/room_run1_vitl/cloud_tsdf/topdown.png` (the fused
     cloud from above, in colour), or a MeshLab screenshot of `cloud_tsdf/mesh.ply`.

5. **Scene graph (main result):**
   - `outputs/room_run1_scene_graph/objects_topdown.png`: the 81 objects, coloured and labelled
     on the room cloud from above.
   - `outputs/room_run1_scene_graph/scene_graph.png`: the graph from the floor. Blue nodes are
     objects that support others (e.g. workbench_14 with three cabinets on it); yellow nodes
     group the rest per class ("chair x 7"). Crop it to the middle if it's too wide.
   - One example detection frame from `outputs/room_run1_scene_graph/memory/visualization/`
     (boxes and masks drawn on the photo).
   - Numbers: 81 objects, 18 classes, 11 object-on-object relations; 39 of the 62 objects that
     cross the lidar plane (63%) are confirmed by the lidar.

6. **Language query:** a small table from `outputs/room_run1_scene_graph/queries.csv`:
   - "office chair" -> chair_130
   - "black tool cabinet" -> cabinet_29
   - "trash can" -> bin_75
   - "workbench" -> workbench_2
   - "laptop" and "computer monitor" fail

   Caption: *"Top-1 is the right kind of object for 4 of 6 queries."*

7. **Limitations and next steps:** over-split objects, some wrong labels, weak small objects,
   no ground truth yet. Next: ground-truth precision/recall (E0), merging duplicates, better
   depth, then two-robot sharing (E1).

## What we can claim

- DovSG's pipeline runs end to end without a depth sensor: no RGB-D camera and no DROID-SLAM.
- Lidar scan matching removes the odometry drift, and that's measured.
- Each step reduces point cloud error against the lidar map.
- The graph contains real objects in the right places; 63% of the checkable ones are confirmed
  by the lidar.

## What not to claim

- **Not object precision/recall.** There is no ground truth yet. Say "confirmed by the lidar".
- **Not "81 real objects".** Some are duplicates of one object. Say "81 object instances".
- **Not accurate 3D reconstruction.** Say "against the lidar map at 18 cm".
- **Not E1 or E2.** Multi-robot sharing hasn't been run.

## Likely questions

- **Why not DROID-SLAM like DovSG?** DovSG runs it with real sensor depth. Ours is predicted
  from one photo, from 7 cm off the floor, at 5 frames per second. The 2D lidar gives more
  reliable metric poses.
- **Why so many "bin" and "cabinet" objects?** Noisy depth makes one object's points land in
  slightly different places in different frames, so DovSG's merge test sometimes keeps them
  apart. Merging same-class overlapping objects is the next fix.
- **Why are some labels wrong ("bunk bed")?** Grounding DINO and RAM see a black tool cabinet
  from 7 cm off the floor, a viewpoint unlike their training images.
- **What does red mean in the figures?** In `comparison.png`, red is error (> 15 cm from a
  lidar wall). In `topdown.png` and `compare.png`, red is the lidar itself.
