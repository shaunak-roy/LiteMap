# MultiSG experiment log

Append-only. One entry per experiment; correct old entries with a new entry, never by editing.
Format: see `.claude/skills/experiment-log/SKILL.md`. Outputs stay in `outputs/` (git-ignored).

Earlier depth experiments (Nov 12–13: ViT-S vs ViT-L, calibration methods) were not logged
here; see the README "Depth pipeline" section.

## E001 — 2026-12-03 — Does the odometry-only point cloud line up with the lidar?

- **Commit:** `61084aa`
- **Branch:** test
- **Machine / device:** OMEN laptop (RTX 5050 8 GB), CPU for the cloud
- **Data:** `room_run1`, 2,413 frames, calibrated ViT-L depth (`outputs/room_run1_vitl/calibrated/depth_mm`)
- **Command(s):** `python3 -m multi_sg.cloud.build --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl`
- **Config:** defaults (voxel 0.02, zmin 0.1, zmax 3.0, edge 1.5, min-frames 2); camera pitch -1° (provisional)
- **Output folder:** `outputs/room_run1_vitl/cloud/`
- **Metrics:** 377 keyframes; 47% of voxels kept; floor z +0.004 m
- **Result:** Lidar walls in `topdown.png` are doubled and fanned: wheel odometry has drifted.
- **Next:** pose correction with lidar scan matching (E002).

## E002 — 2026-12-03 — Can 2D lidar scan matching remove the odometry drift?

- **Commit:** produced with the code committed in `640e73b`
- **Branch:** test
- **Machine / device:** OMEN laptop, CPU
- **Data:** `room_run1`, all 2,413 scans
- **Command(s):** `python3 -m multi_sg.slam.scan_match --run work/data/room_run1/room_run1 --out outputs/room_run1_slam`
- **Config:** res 0.02, rmax 8.0, ins-dist 0.05, ins-yaw 5, good-res 0.03, good-frac 0.6
- **Output folder:** `outputs/room_run1_slam/`
- **Metrics:** 428 scans inserted; median inlier fraction 1.0; 0 weak matches; correction at the
  end 0.61 m / 41.6°, max 1.01 m; wall cells (2 cm, all non-turning scans) 111,946 -> 44,855 (40%)
- **Result:** Walls become single lines and the path closes; the 41.6° is real heading drift.
- **Next:** rebuild the cloud with these poses (E003).

## E003 — 2026-12-03 — How accurate are the clouds against the lidar map?

- **Commit:** produced with the code committed in `640e73b`
- **Branch:** test
- **Machine / device:** OMEN laptop, CPU (Open3D TSDF on CPU)
- **Data:** `room_run1`, 416 keyframes (5 cm / 5°, turning frames skipped)
- **Command(s):**
  - `python3 -m multi_sg.cloud.build --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl --poses outputs/room_run1_slam/poses.csv`
  - `python3 -m multi_sg.cloud.fuse --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl --poses outputs/room_run1_slam/poses.csv --dovsg outputs/room_run1_dovsg`
  - `python3 -m multi_sg.cloud.evaluate --run work/data/room_run1/room_run1 --poses outputs/room_run1_slam/poses.csv --cloud odometry=outputs/room_run1_vitl/cloud/cloud.ply --cloud lidar-refined=outputs/room_run1_vitl/cloud_slam/cloud.ply --cloud lidar-refined+TSDF=outputs/room_run1_vitl/cloud_tsdf/cloud.ply --out outputs/room_run1_vitl/eval`
- **Config:** TSDF voxel 0.02, trunc 4 voxels, min-weight 3; DovSG outlier filter nb 30 / std 1.5;
  evaluation slice 18 ± 5 cm, tol 5 cm, reference cells need >= 3 lidar hits
- **Output folder:** `outputs/room_run1_vitl/{cloud_slam,cloud_tsdf,eval}/`, `outputs/room_run1_dovsg/`
- **Metrics (slice at lidar height vs lidar map):**

  | Cloud | Median | Within 5 cm | Within 15 cm | Completeness |
  |---|---|---|---|---|
  | odometry | 24.0 cm | 16% | 35% | 16% |
  | lidar-refined | 10.0 cm | 34% | 63% | 25% |
  | lidar-refined + TSDF | 6.4 cm | 47% | 73% | 11% |

  TSDF: 204,303 points, 317,272 triangles, floor z +0.003 m. A min-weight 2 trial gave 8.4 cm
  median, 41% within 5 cm, 12% completeness, so weight 3 was kept.
- **Result:** Pose correction more than halves the error; TSDF removes most of the rest but is
  sparse. Caveats: one height only; depth was calibrated on the same lidar.
- **Next:** DovSG scene graph on the export (E004); depth cleanup with the lidar.

## E004 — 2026-12-05 — Does DovSG's pipeline build a scene graph from our export?

- **Commit:** dirty tree on top of `640e73b` (new `perception/scene_graph.py`, `query_objects.py`, `evaluate.py --objects`; committed right after this entry)
- **Branch:** test
- **Machine / device:** OMEN laptop, RTX 5050 8 GB; Grounding DINO, SAM 2, CLIP on CUDA, RAM on CPU; `.venv-dovsg` (Python 3.11, torch 2.15+cu132)
- **Data:** `outputs/room_run1_dovsg` (E003 export), all 416 keyframes (interval 1)
- **Command(s):**
  - `.venv-dovsg/bin/python src/multi_sg/perception/scene_graph.py --export outputs/room_run1_dovsg --out outputs/room_run1_scene_graph`
  - `.venv-dovsg/bin/python src/multi_sg/perception/query_objects.py outputs/room_run1_scene_graph "office chair" "black tool cabinet" "laptop" "trash can" "workbench" "computer monitor"`
  - `python3 -m multi_sg.cloud.evaluate --run work/data/room_run1/room_run1 --poses outputs/room_run1_slam/poses.csv --objects outputs/room_run1_scene_graph --out outputs/room_run1_scene_graph/eval`
- **Config:** DovSG thresholds box/text 0.2, NMS 0.5; association 0.5/0.4/0.1 >= 0.75; >= 3 detections;
  resolution 0.02 m; add-classes = lab list in scene_graph.py; dropped classes wheel, tire, ceiling,
  pillar, beam; pytorch3d box3d_overlap replaced by an exact SciPy stand-in
- **Output folder:** `outputs/room_run1_scene_graph/`
- **Metrics:**
  - Detection: ~5.7 s/frame (40 min for 416 frames).
  - 1,306 objects before filtering -> 157 with >= 3 detections -> 156 instances -> 81 after dropping
    structure/part classes (52 of the 75 dropped were "wheel").
  - Classes (81): bin 15, cabinet 12, cart 9, computer 8, chair 8, trash can 5, workbench 4, stool 3,
    monitor 3, bunk bed 3, container 2, table 2, box 2, equipment 1, measuring tape 1, bowling ball 1,
    trailer truck 1, laptop 1.
  - Relations: all "on" (no inside/belong); 15 object-on-object edges before dropping, 11 after
    (e.g. cabinet_67/68/70/134 on workbench_9/14, chair_179 on stool_72).
  - Lidar check: 62 of 81 objects reach the lidar plane (18 ± 5 cm); 39 of those 62 have points within
    5 cm of a lidar wall cell.
  - CLIP queries, top-1 of the right kind: office chair (chair_130), black tool cabinet (cabinet_29),
    trash can (bin_75), workbench (workbench_2) yes; laptop (bin_181), computer monitor (chair_74) no.
- **Result:** DovSG's pipeline runs end to end on our lidar-posed monocular depth and gives a usable
  but noisy graph: real objects are found and placed, but objects are over-split (bin x 15,
  computer x 8), some labels are wrong (black tool cabinets as "bunk bed"/"bin"), and small objects
  (laptop, monitor) are weak. No ground truth yet, so no precision/recall.
- **Next:** hand-label ground truth (object list + positions from the lidar map) for precision/recall
  and position error (E0); tune association/merge for over-splitting.
