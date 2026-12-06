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

## E005 — 2026-12-06 — Same pipeline on a second room (small_run1 maze): poses, depth, clouds

- **Commit:** dirty tree on top of `d1466ef` (data.py skips pose-less frames; fuse.py `--max-depth`; calibrate.py non-monotone fallback fix; new tools/path_drift.py, tools/calib_fit_plot.py)
- **Branch:** test
- **Machine / device:** OMEN laptop, RTX 5050 (depth), CPU (rest)
- **Data:** `data/small_run1`, 2,370 frames with pose (frames 0–3 have no /odom yet and are skipped), per-photo `scans/`; same robot and `config/mbot_mount.yaml` as room_run1
- **Command(s):**
  - `python3 -m multi_sg.slam.scan_match --run data/small_run1 --out outputs/small_run1_slam`
  - `python3 -m multi_sg.tools.path_drift --run data/small_run1 --poses outputs/small_run1_slam/poses.csv --out outputs/small_run1_slam` (and the same for room_run1)
  - `python3 -m multi_sg.depth.run_frames --frames data/small_run1/frames --encoder vitl --out outputs/small_run1_vitl`
  - `python3 -m multi_sg.depth.calibrate --run data/small_run1 --depth outputs/small_run1_vitl/depth_mm --every 5` then `--apply`
  - `python3 -m multi_sg.cloud.build` (odometry and `--poses`), `python3 -m multi_sg.cloud.fuse --poses ... --dovsg outputs/small_run1_dovsg`, and again with `--max-depth 1.0 --out outputs/small_run1_vitl/cloud_tsdf_max1m --dovsg outputs/small_run1_dovsg_max1m`
  - `python3 -m multi_sg.cloud.evaluate --run data/small_run1 --poses outputs/small_run1_slam/poses.csv --cloud ... (4 clouds) --out outputs/small_run1_vitl/eval`
- **Config:** identical to E002/E003 (ViT-L Hypersim 518, logpwl_fw, scan match res 0.02 / 5 cm / 5°, TSDF 0.02 / trunc 4 / weight 3, zmax 3.0) plus the new 1.0 m cut
- **Output folder:** `outputs/small_run1_{slam,vitl,dovsg,dovsg_max1m}/`
- **Metrics:**
  - Drift (end − start): odometry 48 cm / 9.9° → corrected 10 cm / 2.7°; direct first-vs-last scan ICP 10 cm / 4.4° (corrected end within 3.1 cm of it). room_run1 by the same script: 72 cm / 34.5° → 11 cm / 7.1° (ICP check 5.4 cm). Wall cells 18,322 → 5,953.
  - Calibration (held-out, 279 frames): raw 212% → logpwl_fw 2.5% lidar, 2.4% < 1.5 m, 1.4% floor.
  - Clouds vs lidar walls (median / mean / ≤5 cm / ≤15 cm / coverage / points): odometry 10.0 / 11.3 cm / 35% / 67% / 64%; lidar poses 0.0 / 3.0 / 79% / 96% / 97%; TSDF 0.0 / 1.7 / 87% / 98% / 74% / 125,485; TSDF 1.0 m 0.0 / 0.4 / 99% / 100% / 64% / 26,106. (Median 0.0 = more than half the points inside a 2 cm lidar cell.)
- **Result:** Same conclusions as room_run1, with much better numbers because the maze walls are within 1–3 m. Raw depth is ~3× too far here (closer walls, 7 cm camera); per-frame calibration removes it. Cloud scores are not independent of the lidar (depth calibrated on it).
- **Next:** DovSG on both exports, scored against tape GT (E006).

## E006 — 2026-12-06 — DovSG scene graph on small_run1 vs tape ground truth (1.0 m cut vs no cut)

- **Commit:** dirty tree on top of `d1466ef` (scene_graph.py run name in titles; new perception/score_gt.py, poster/small_run1_figures.py)
- **Branch:** test
- **Machine / device:** OMEN laptop RTX 5050; detection ~5–6 s/frame. First run hung inside the NVIDIA driver at frame 91 (unkillable, GPU 0%); reboot fixed it, cache resumed. Disk was full (843 MB free); caches cleared.
- **Data:** 342 keyframes; `data/small_run1/gt_objects.csv` (10 objects, tape distance from start to nearest surface; AprilTag wall at (0.35, 0))
- **Command(s):**
  - `.venv-dovsg/bin/python src/multi_sg/perception/scene_graph.py --export outputs/small_run1_dovsg_max1m --out outputs/small_run1_scene_graph`
  - same with `--export outputs/small_run1_dovsg --out outputs/small_run1_scene_graph_nocut` (detection cache hard-linked: identical keyframes and photos; only the 3D steps rerun)
  - `.venv-dovsg/bin/python src/multi_sg/perception/score_gt.py --sg <sg> --gt data/small_run1/gt_objects.csv --export <export> --cloud <cloud> --poses outputs/small_run1_slam/poses.csv --run data/small_run1 --out <sg>/gt --verify <sg>/gt/verified.csv`
  - `python3 poster/small_run1_figures.py`
- **Config:** DovSG as E004 (same add-classes and drop-classes). Matching: AprilTag by position (≤ 15 cm); others by DovSG CLIP query top-3 within ±30 cm of tape distance, one-to-one by similarity; by-eye check of crops.jpg rejected pencil→wall post (both) and one duplicate (blue post). Label-word CLIP text similarity was tried first and dropped (0.6–0.7 for any pair of words).
- **Output folder:** `outputs/small_run1_scene_graph{,_nocut}/`, figures `outputs/small_run1_*`, table `outputs/small_run1_comparison.{md,csv,png}`
- **Metrics:**

  | | 1.0 m cut | no cut (3 m) |
  |---|---|---|
  | objects / classes | 66 / 18 | 138 / 26 |
  | recall (10 / without tape measure, pencil) | 70% / 75% | 80% / 88% |
  | missed | suitcase, bucket, pencil | suitcase, pencil |
  | range error of found (mean / median) | 4.2 / 2.0 cm | 6.6 / 4.2 cm |
  | AprilTag wall x (tape 0.35) | 0.33 m (`qr code_2`) | 0.29 m |
  | objects that are a GT object | 11 (17%), 4 split copies | 16 (12%), 8 split copies |
  | rest on lidar walls / other | 53 / 2 | 86 / 36 |

  Labels DovSG gave: paper towel "sculpture", soda can "trash can", sanitizer "container"/"bottle", tape measure "yellow", bucket "bin", AprilTag "qr code"; basketball and helmet correct.
- **Result:** The 1.0 m cut gives the cleaner cloud but loses objects only seen from far: the suitcase was detected as "luggage" (conf ≤ 0.80) in 6 frames, all 2–3 m away, and the cut removed 100% of its pixels. Without the cut it is still missed (detections merged into a wall object / < 3 detections). Most non-GT objects are maze panels and posts (on the lidar walls), labelled barrier/bin/cabinet.
- **Next:** merge same-object split copies; consider keeping the 1.0 m cut for the cloud but the 3 m range for detection.

## E007 — 2026-12-06 — Where DovSG put each object vs where the lidar says it is (small_run1)

- **Commit:** dirty tree on top of `d1466ef` (new poster/small_run1_reality_vs_dovsg.py)
- **Command(s):** `python3 poster/small_run1_reality_vs_dovsg.py --variant nocut` (and `--variant max1m`)
- **Config:** lidar map (corrected poses, every 2nd non-turning scan, 2 cm cells hit >= 3 times); free-standing blobs = connected components < 0.8 m across; blob assigned to a GT object if |blob nearest range - tape| <= 0.15 m (one-to-one, best first); soda can, tape measure, pencil are below the 18 cm lidar plane and get no blob; AprilTag uses its taped (0.35, 0). Tolerance 0.15 (not 0.12) because the suitcase blob is 1.29 m vs tape 1.42 m; DovSG's own "luggage" masks in frames 97-99, 152-153 land on that blob (centres (-0.41..-0.70, +1.20..+1.51)), confirming it.
- **Output:** `outputs/small_run1_reality_vs_dovsg_{nocut,max1m}.{png,csv}`
- **Metrics (no cut):** lidar blobs vs tape: within 8 cm for 5 objects, 13 cm for the suitcase. DovSG centre vs lidar blob centre: AprilTag 2, bucket 2, helmet 5, sanitizer 6, paper towel 13, basketball 16 cm (mean 7 cm over 6). 1.0 m cut: helmet 18 cm (a different split copy matched), bucket missed.
- **Result:** Where DovSG finds an object, it puts it within about 2-16 cm of where the lidar independently sees it. Missed: suitcase (lidar sees it clearly; DovSG merged its detections into a wall) and pencil.

## E008 — 2026-12-06 — E0 (ground truth vs DovSG) for small_run1, same method and tools as room_run1

- **Commit:** dirty tree on top of `1b2086d` (pulled E0 tools; gt_figure.py gains opt-in `--fit-inside`; new scripts/run-e0-small.sh, poster/trim_gap.py)
- **Data:** no-cut scene graph `outputs/small_run1_scene_graph_nocut` (138 objects, merge off, as E0); hand review `data/small_run1_objects_gt.csv`: every object judged by eye on crops of its detections (4 largest per object); one added row (suitcase, position from the lidar blob); pencil left out (position unknown)
- **Rules:** right name = the object's category or a direct synonym (as score_objects.CLASS_GROUPS); maze panels and posts = "maze wall" (barrier/barricade/wall right; bin/cabinet/locker/box/... wrong, as room_run1's "fake wall"); bucket->"bin" and AprilTag->"qr code" counted wrong (close); split copies of one object = duplicates, the copy with most detections is the object
- **Command:** `scripts/run-e0-small.sh`
- **Output:** `outputs/small_run1_e0/figures/`, poster copy `outputs/small_run1_E0_poster_highlights.png`
- **Metrics:** 138 detections: 50 right name, 66 wrong name, 1 not real (floor patch), 21 duplicates -> 84% are real objects, 36% get the right name, 0 of 37 'bins' were bins (room_run1: 91% / 38% / 0 of 20). Of the 117 non-duplicate real detections, 93 are maze wall pieces. score_objects class-aware numbers are not meaningful here (its synonym list lacks maze wall ~ barrier; positions are DovSG's own in review mode, as in room_run1).
- **Result:** Same picture as room_run1: DovSG finds real things (84-91%) but names about a third right, and every "bin" is something else (here the maze posts).
- **Check:** gt_figure.py default output unchanged (byte-identical to the original tool on this laptop for room_run1).

## Note — 2026-12-06 — Project renamed MultiSG -> LiteMap; package multi_sg -> litemap

Not an experiment. The Python package moved from `src/multi_sg` to `src/litemap` (git mv), and
every command now reads `python3 -m litemap...` instead of `python3 -m multi_sg...`. The commands
in the entries above are kept as they were run; replace `multi_sg` with `litemap` to rerun them.
Checks after the rename: imports and compileall clean; tests/synth_cloud_test.py passes;
`litemap.slam.scan_match` on small_run1 reproduces `outputs/small_run1_slam/poses.csv` exactly.
After pulling: run `uv pip install -e . --no-deps` (or `uv sync`) once so `import litemap` resolves.
