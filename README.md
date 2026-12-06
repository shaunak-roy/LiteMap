# LiteMap

**LiteMap: open-vocabulary semantic mapping with one camera and a 2D lidar.**
(Formerly MultiSG; the Python package is `litemap`, formerly `multi_sg`.)

LiteMap builds a 3D map of a room, with every object named, from what an MBot sees. The robot drives
around with a 640x480 camera and a 2D lidar. We turn the photos into calibrated metric
depth, find and describe the objects in them, and, as the next step, fuse those into one
graph of objects and how they relate (`cup on table`, `book inside cabinet`).

The object side uses [DovSG](https://github.com/BJHYZJ/DovSG) unmodified, as a git
submodule. Everything in `src/` is ours.

## Progress log

Newest first. Each entry says what changed and where to pick up. Every number is in
`experiments/LOG.md` with the command that made it.

**Dec 5, 2026: first DovSG scene graph of room_run1 (E004)**
- New `src/litemap/perception/scene_graph.py`: runs DovSG's own memory pipeline (RAM,
  Grounding DINO, SAM 2, CLIP -> merge across frames -> scene graph) on the export, on the OMEN
  laptop's 8 GB GPU. Two workarounds: RAM runs on the CPU, and an exact SciPy stand-in replaces
  `pytorch3d.ops.box3d_overlap`. DovSG's files are unchanged.
- Result: 81 objects of 18 classes, 11 object-on-object relations (e.g. cabinets on
  workbenches). 39 of the 62 objects that cross the lidar plane are confirmed by the lidar
  (`evaluate.py --objects`). CLIP text queries (`query_objects.py`) pick the right kind of
  object for 4 of 6 queries.
- Problems: objects are over-split (bin x 15), some labels are wrong (tool cabinets as "bunk
  bed"), small objects are weak, and there is no ground truth yet.
- `.venv-dovsg` set up on the OMEN laptop (torch 2.15 cu132); setup steps are under
  [Scene graph](#scene-graph-litemapperceptionscene_graphpy). The checkpoints (11 GB) are in
  `third_party/DovSG/checkpoints`, git-ignored.
- Report and poster notes updated: [docs/interim-results.md](docs/interim-results.md),
  [docs/poster-notes.md](docs/poster-notes.md).
- Poster: `python3 poster/build_poster.py` writes `poster/poster.pdf` (48 x 36 in, one page) and
  `poster/preview.png`. Every number is read from `outputs/`, so rerunning it after new results
  updates the poster. The PDF and figures are not in git (images and large files stay out).
- `scene_graph.py --ram-device cuda` runs RAM on the GPU on a 16 GB card (CAEN); see
  [Scene graph on CAEN](#scene-graph-on-caen).
- **Pick up here:**
  1. Ground truth for E0: list the room's objects with positions (from the lidar map or tape),
     then compute precision, recall and position error against `objects.csv`.
  2. Merge same-class objects whose footprints overlap, to fix over-splitting.
  3. Better depth (UniDepth or Metric3D v2; drop depth behind lidar walls).

**Dec 3, 2026: lidar pose correction, TSDF fusion, DovSG export, first measured results**
- Ran the point cloud on real data (`room_run1`, ViT-L depth). With wheel odometry the walls
  were doubled: odometry drifted up to 1 m and 42° in heading over the 8.8 min run.
- New `litemap.slam.scan_match`: 2D lidar scan-to-map matching corrects the poses. The path
  now closes on itself and walls are single lines. `cloud.build` and `data.Run` take the
  corrected poses with `--poses`.
- New `litemap.cloud.fuse`: DovSG's per-frame outlier filter + Open3D TSDF fusion (removes
  the "fans" of wrong depth behind objects), and the export of a run in DovSG's input format.
- New `litemap.cloud.evaluate`: scores clouds against the lidar map at lidar height. Results:
  median error 24.0 cm (odometry) -> 10.0 cm (corrected poses) -> 6.4 cm (+ TSDF); the TSDF
  cloud covers only 11% of the walls. Write-up: [docs/interim-results.md](docs/interim-results.md),
  poster notes: [docs/poster-notes.md](docs/poster-notes.md).
- **Pick up here:** (1) copy the DovSG export to CAEN and run the four scene-graph steps
  ([Scene graph on CAEN](#scene-graph-on-caen)); (2) improve depth: drop depth points behind
  lidar walls, allow walls beyond 3 m in the TSDF, try UniDepth / Metric3D v2, and score each
  with `evaluate`.

## Status at a glance

| Stage | Status | Where |
|---|---|---|
| Record a run (photos + odometry + lidar) | done, outside this repo (`record_room.py`) | runs published on the repo's `data` release |
| Camera intrinsics (checkerboard) | done | `litemap/camera/`, `config/camera_calibration.yaml` |
| Camera/lidar mounting on the robot | done, two values provisional | `config/mbot_mount.yaml`, `litemap/tools/overlay.py` |
| Load a run with poses and lidar in every frame | done | `litemap/data.py` |
| Metric depth for every photo (Depth Anything V2) | done | `litemap/depth/run_frames.py`, `scripts/setup-rgbd.sh` |
| Depth corrected per frame with lidar + floor | done | `litemap/depth/calibrate.py` |
| Tools to inspect depth and lidar | done | `litemap/tools/` |
| 3D point cloud of a run (calibrated depth + odometry poses) | done, run on room_run1 | `litemap/cloud/build.py`, `scripts/greatlakes-cloud.sbatch` |
| Pose correction with 2D lidar scan matching | done (Dec 3) | `litemap/slam/scan_match.py` |
| TSDF fusion (Open3D) + DovSG outlier filter | done (Dec 3), sparse: 11% wall coverage | `litemap/cloud/fuse.py` |
| Cloud accuracy vs the lidar map | done (Dec 3) | `litemap/cloud/evaluate.py` |
| Object detection, masks and CLIP features (single image / live) | done | `litemap/perception/` |
| Export runs in DovSG's input format | done (Dec 3) | `litemap/cloud/fuse.py --dovsg` |
| Objects fused across frames into 3D instances | done (Dec 5), over-split | `litemap/perception/scene_graph.py` |
| Scene graph (objects + `on` / `inside` / `belongs`) | done (Dec 5): 81 objects, 11 relations | `litemap/perception/scene_graph.py` |
| Text query -> object (CLIP) | done (Dec 5): 4 of 6 queries right | `litemap/perception/query_objects.py` |
| Ground truth for objects (E0 precision/recall) | **to do** | |
| Updating the graph when the room changes | **to do** | |

## Repository layout

```
LiteMap/
├── config/                         all configuration and calibration results
│   ├── mbot_mount.yaml             where the camera and lidar sit on the robot + intrinsics
│   ├── camera_calibration.yaml     checkerboard result: K + distortion (640x480, RMS 0.88 px)
│   └── camera_calibration.npz      the same, as numpy arrays
├── scripts/                        setup scripts (run them from anywhere)
│   ├── setup-rgbd.sh               one-command depth pipeline (Linux / macOS)
│   ├── setup-rgbd.ps1              the same for Windows / CAEN lab PCs
│   ├── setup-dovsg-caen.ps1        DovSG fingerprinting environment on a CAEN PC
│   ├── greatlakes-cloud.sbatch     Great Lakes GPU job: depth + calibration + point cloud
│   └── run-e0-small.sh             ground truth vs DovSG figures for small_run1 (the maze)
├── experiments/LOG.md              append-only log of every experiment (commands, numbers)
├── poster/
│   ├── build_poster_final.py       the final LiteMap poster (55x36 in): print PDF + Acrobat-editable PDF
│   ├── build_poster.py             the earlier 48x36 in poster (Dec 5)
│   ├── e0_with_photos.py, trim_gap.py, small_run1_*.py   figure helpers for the poster
│   └── fonts/                      Source Sans 3 (SIL OFL), embedded so the PDF text stays editable
├── src/litemap/                    all our code, one Python package (was src/multi_sg)
│   ├── paths.py                    repo locations (config/, work/, outputs/, DovSG), defined once
│   ├── data.py                     loads a recorded run: photos, odom poses, lidar, transforms
│   ├── camera/                     the MBot camera
│   │   ├── stream.py               reads the ffmpeg TCP stream (shared by every live tool)
│   │   ├── view.py                 minimal live view
│   │   ├── capture_images.py       saves checkerboard frames for calibration
│   │   └── calibrate_intrinsics.py computes K + distortion -> config/camera_calibration.*
│   ├── depth/                      depth for every photo
│   │   ├── metric_depth.py         loads Depth Anything V2 metric weights, predicts metres
│   │   ├── run_frames.py           runs the depth model on every photo of a run (resumable)
│   │   ├── calibrate.py            per-frame correction of network depth with lidar + floor
│   │   └── video.py                older path: depth for every frame of a video file
│   ├── cloud/                      one 3D point cloud per run
│   │   ├── backproject.py          depth -> camera-frame points, edge filter, keyframes
│   │   ├── build.py                fuses keyframes into voxels -> cloud.ply, topdown.png (--poses)
│   │   ├── fuse.py                 Open3D TSDF fusion + DovSG outlier filter; DovSG export
│   │   └── evaluate.py             scores clouds against the lidar map; result figures
│   ├── slam/                       pose correction
│   │   └── scan_match.py           2D lidar scan-to-map matching -> corrected poses.csv
│   ├── tools/                      interactive viewers and checks
│   │   ├── check_frame.py          photo + lidar dots, raw depth, calibrated depth
│   │   ├── view_depth.py           hover to read depth / 3D point; ground-truth entry mode
│   │   ├── overlay.py              lidar drawn on photos, to check the mounting
│   │   ├── path_drift.py           odometry vs corrected path; end-to-start drift
│   │   └── calib_fit_plot.py       per-frame depth calibration fit figure
│   └── perception/                 objects, with DovSG (runs in .venv-dovsg)
│       ├── fingerprint_image.py    one image -> labels, boxes, masks, CLIP features
│       ├── live_fingerprint.py     the same on the live MBot stream
│       ├── view_fingerprints.py    shows every detected segment in a saved result
│       ├── scene_graph.py          DovSG memory pipeline on an exported run -> objects + scene graph
│       ├── query_objects.py        text query -> objects, by CLIP similarity
│       └── score_gt.py             scene graph vs tape-measured objects (small_run1)
├── tests/synth_cloud_test.py       synthetic room check for litemap.cloud (no GPU needed)
├── docs/
│   ├── handoff.md                  start here in a new session: pipeline, data to copy, next steps (Dec 5)
│   ├── handoff-point-cloud.md      notes for running the point cloud on another machine (Dec 2, done)
│   ├── interim-results.md          one-page results report (updated Dec 5)
│   ├── poster-notes.md             what to present on the poster (updated Dec 5)
│   └── references.md               references for the poster and report
├── third_party/DovSG/              git submodule, pinned, not modified
├── pyproject.toml, uv.lock         depth pipeline dependencies
└── .python-version                 3.12
```

<details>
<summary>Where things moved in the December 2026 reorganization</summary>

| Before | Now |
|---|---|
| `./setup-rgbd.sh`, `.\setup-rgbd.ps1` | `scripts/setup-rgbd.sh`, `scripts\setup-rgbd.ps1` |
| `scripts/setup_caen.ps1` | `scripts/setup-dovsg-caen.ps1` |
| `src/camera_utils/calibration/calibration.yaml/.npz` | `config/camera_calibration.yaml/.npz` |
| `src/camera_utils/camera_view.py` | `python3 -m litemap.camera.view` |
| `src/camera_utils/calibration/capture_images.py` | `python3 -m litemap.camera.capture_images` |
| `src/camera_utils/calibration/calibrate_camera.py` | `python3 -m litemap.camera.calibrate_intrinsics` |
| `python -m multi_sg.run_frames` / `.calibrate` / `.metric_depth` | `litemap.depth.run_frames` / `.calibrate` / `.metric_depth` |
| `python -m multi_sg.rgbd` | `litemap.depth.video` |
| `python -m multi_sg.check_frame` / `.overlay`, `view_depth.py` | `litemap.tools.check_frame` / `.overlay` / `.view_depth` |
| `src/fingerprint/*.py` | `src/litemap/perception/*.py` |
| `src/multi_sg/`, `python3 -m multi_sg...` (Dec 6: project renamed MultiSG -> LiteMap) | `src/litemap/`, `python3 -m litemap...` |

</details>

Generated and downloaded files go in `work/` (models, run zips, calibration images,
sample images), `outputs/` (depth results) and `fingerprints/`. All three are git-ignored, as are images and model weights.

## Getting the code

```bash
git clone --recurse-submodules https://github.com/shaunak-roy/LiteMap.git
cd LiteMap
```

**Had a clone from before Dec 6 (when the package was `multi_sg`)?** After pulling, run this once in the
repo folder so `python3 -m litemap...` works:

```bash
uv pip install -e . --no-deps
```

If you already cloned without `--recurse-submodules`, run `git submodule update --init`.

The repo needs **two separate Python environments**, because DovSG's pinned packages do
not support Python 3.12:

| Environment | Python | Used by | Made by |
|---|---|---|---|
| `.venv` | 3.12 | everything except `perception/` | `scripts/setup-rgbd.sh` / `.ps1` |
| `.venv-dovsg` | 3.10 or 3.11 | `litemap/perception/` | the steps below, or `scripts/setup-dovsg-caen.ps1` |

---

## Depth pipeline (setup-rgbd)

`scripts/setup-rgbd.sh` (Linux/macOS) and `scripts/setup-rgbd.ps1` (Windows) take a recorded run and
produce calibrated metric depth for every photo in one command. They install whatever is
missing first, so they also work on a fresh machine or a CAEN PC whose profile was wiped.

### What a recorded run is

A run is the folder written by `record_room.py` on the robot:

```
room_run1/
├── frames/NNNNNN.jpg    640x480 photos
├── frames.csv           i, t, file, x, y, yaw, scan_dt   (odometry pose at each photo)
├── scans/NNNNNN.npz     ranges, angles, t                (nearest lidar scan to each photo)
└── info.txt
```

Runs are shared as zips on the GitHub release named **`data`**. To add a new room, zip
the run folder, upload the zip to that release, and pass its name (without `.zip`) to the
script.

### Usage

```bash
scripts/setup-rgbd.sh room_run1                  # a run zip on the "data" release
scripts/setup-rgbd.sh ~/Downloads/new_room.zip   # a local zip, or an https://...zip URL
scripts/setup-rgbd.sh ~/data/room_run1           # a run folder (or its frames/ folder)
ENCODER=vits scripts/setup-rgbd.sh room_run1     # faster, less accurate model (vits | vitb | vitl)
scripts/setup-rgbd.sh some_video.mp4             # older mode: uncalibrated depth for a video
```

On Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup-rgbd.ps1 room_run1
powershell -ExecutionPolicy Bypass -File .\scripts\setup-rgbd.ps1 room_run1 -Encoder vits
```

### What it does

1. **Installs the tools.** It installs uv if needed, then Python 3.12, numpy, PyAV and
   OpenCV.
2. **Picks a PyTorch build your GPU driver can run.** It reads the CUDA version from
   `nvidia-smi`: 13.2 or newer gets `cu132`, 12.8 or newer gets `cu128`, 12.6 or newer
   gets `cu126`, and anything else, or no NVIDIA GPU, gets the CPU build. Macs get the
   standard build, which can use the Apple GPU.
3. **Downloads the model.** It clones Depth-Anything-V2, pinned to one commit, into
   `work/Depth-Anything-V2`, and downloads the metric (Hypersim) weights into
   `work/checkpoints/`.
4. **Gets the run.** Zips are downloaded and unpacked once, into `work/data/`.
5. **Runs depth on every photo** with `litemap.depth.run_frames` (ViT-L by default). This
   step is resumable: frames that already have depth are skipped.
6. **Calibrates every frame** with `litemap.depth.calibrate --apply` (see below).
7. **Offers to open `check_frame`** if you have a display.

Expect about 10x slower runs on CPU than on a GPU.

### Output

```
outputs/<run>_<encoder>/
├── depth_mm/                 raw network depth
├── calibrated/depth_mm/      calibrated depth: 16-bit PNG, millimetres, 0 = invalid,
│                             same file names as the photos
├── calibrated/preview/       side-by-side images for checking by eye
└── run.json                  model, encoder, device, status
```

Depth is the camera's forward distance Z (OpenCV optical frame), not the straight-line
range.

### Why calibration is needed

Depth Anything V2 gets the order of things right but the scale wrong. The model was
trained on cameras mounted much higher than ours (7 cm off the floor), so near objects
come out about twice as far away as they really are. `calibrate.py` fixes this one frame
at a time, using two sets of points whose true depth is known without a tape measure:

- **Lidar:** each lidar return is projected into the photo, with the robot's motion
  between photo and scan compensated. Image columns at depth edges are skipped.
- **Floor:** pixels below the horizon where the floor is visible. Their depth follows from
  the camera height and tilt in `config/mbot_mount.yaml`.

The fit is robust to outliers (RANSAC, then weighted least squares) and must stay
monotone, so more network depth always means more real depth. Points are split 70/30,
and accuracy is measured only on the held-out 30%.

Reported held-out error with ViT-L on `room_run1`: **2.4% under 1.5 m, 1.2% on the
floor, about 11% overall**. Before calibration, near depth was off by 82–104%.

### Inspection tools

Activate the depth environment first with `source .venv/bin/activate` (Windows:
`.venv\Scripts\activate`).

| Command | What it shows |
|---|---|
| `python3 -m litemap.tools.check_frame --run <run folder>` | Photo with lidar dots, raw depth and calibrated depth for any frame. Jump by number (`830`), time (`3:00`) or `r` for a random frame. Hover to compare against the lidar. |
| `python3 -m litemap.tools.view_depth --rgb-dir <frames> --depth-dir <depth_mm>` | Hover to read depth, range and the 3D point. `--gt file.csv` adds a mode for typing in tape-measured distances. |
| `python3 -m litemap.tools.overlay --run <run folder>` | Lidar drawn on photos plus a top-down view, to check the camera/lidar mounting. |
| `python3 -m litemap.depth.calibrate --run <run> --depth <depth_mm>` | Compares calibration methods (raw, one scale, lidar-only, lidar + floor) on held-out points. |

Each script lists its keyboard controls with `--help`.

### Things to know

- **The setup scripts run `uv add` every time**, which rewrites `pyproject.toml` and
  `uv.lock`. A machine with a different GPU setup will show those files as modified.
  Don't commit those changes by accident.
- **Robot frames** (`data.py`): `world` is the odometry frame, `robot` is x forward,
  y left, z up with its origin on the floor, and `cam` is the OpenCV optical frame. A
  transform `T_a_b` maps points in frame b to frame a. Each frame exposes
  `f.rgb, f.K, f.T_world_cam, f.scan_cam, f.turning`.
- **Frames taken while turning** (more than 1° of yaw between photo and scan) are flagged.
  Their lidar isn't used for calibration.

---

## Point cloud (litemap.cloud)

`litemap.cloud.build` turns a run with calibrated depth into one coloured 3D point cloud in
the odometry world frame (z up, floor at z = 0). By default it uses wheel-odometry poses;
`--poses` gives it lidar-corrected ones (see [Pose correction](#pose-correction-litemapslamscan_match)).
For the cleanest cloud use `litemap.cloud.fuse` (TSDF) instead.

```bash
python3 -m litemap.cloud.build --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl
```

For each keyframe (a new one every 5 cm or 5° of odometry; frames taken while turning are skipped):

1. Read the calibrated depth (`calibrated/depth_mm/`, millimetres) as metres.
2. Keep pixels with depth in 0.10–3.0 m (`--zmin`, `--zmax`; depth beyond 1.5 m is about
   11% off) that are not on a depth edge. Monocular depth blurs object boundaries into
   "flying pixels" between foreground and background. A pixel is dropped when its inverse
   depth changes faster than 1.5x the rate on the floor (`--edge`), which is the steepest any
   real surface can look from a camera 7 cm above the floor.
3. Backproject: `X = (u - cx) Z / fx`, `Y = (v - cy) Z / fy` in the camera frame, then move
   the points to the world with `T_world_cam` from `data.py`.
4. Average all points into 2 cm voxels (`--voxel`), keeping a voxel only if at least 2
   keyframes saw it (`--min-frames`).

It writes `outputs/<run>_<encoder>/cloud/`:

| File | What it is |
|---|---|
| `cloud.ply` | the cloud (x y z in metres, RGB, `frames` = keyframes that saw each voxel); open it in CloudCompare or MeshLab |
| `topdown.png` | left: the cloud from above in colour. Right: cloud obstacles (grey) against the lidar (red) and the odometry path (blue) |
| `keyframes.csv`, `summary.json` | frames used, parameters, counts, and the floor height found (should be about 0) |

**Checking it:** in `topdown.png`, the grey walls should sit under the red lidar, and walls
seen twice (for example after a loop) should coincide. Doubled or smeared walls mean odometry
drift. The next step then is pose refinement, starting with 2D lidar scan matching, before
the cloud is used downstream.

Tested on a synthetic room with exact depth, where every point lands within 0.3 mm of the
true surface. With edge-blurred depth, the edge filter cuts voxels more than 5 cm off a
surface from 4.8% to 1.5%.

### Pose correction (litemap.slam.scan_match)

Wheel odometry drifts, mostly in heading. `scan_match` corrects every frame's pose with the
2D lidar. Written for this project; no ROB 550 code.

```bash
python3 -m litemap.slam.scan_match --run work/data/room_run1/room_run1 --out outputs/room_run1_slam
```

For each scan in order: predict the pose from the previous corrected pose plus the odometry
step; align the scan to a 2 cm distance field of all scans accepted so far (Gauss-Newton on
x, y, yaw; Huber weights; points more than 30 cm from any wall ignored; a weak prior towards
the prediction); add the scan to the map if the match is good and the robot has moved 5 cm
or turned 5°. Scans taken while turning are matched but never added. Matching against the
whole map, not only the previous scan, pulls the pose back onto known walls when the robot
returns somewhere, which bounds drift in a room-sized run. There is no pose graph or explicit
loop closure.

Writes `poses.csv` (i, t, x, y, yaw + odometry + match quality), `compare.png` (all scans with
odometry vs corrected poses) and `summary.json`. On room_run1: 23 s, 2 cm wall cells 111,946
-> 44,855, final correction 0.6 m and 42°.

Use the poses with `python3 -m litemap.cloud.build ... --poses outputs/room_run1_slam/poses.csv`
(writes to `cloud_slam/`).

### TSDF fusion and DovSG export (litemap.cloud.fuse)

```bash
python3 -m litemap.cloud.fuse --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl --poses outputs/room_run1_slam/poses.csv --dovsg outputs/room_run1_dovsg
```

Same keyframes and edge filter as `build`. Each frame then goes through DovSG's statistical
outlier filter (`get_inlier_mask`: 30 neighbours, 1.5 std), and all frames are fused in an
Open3D TSDF volume (2 cm voxels, truncation 4 voxels). A surface is kept only where its
accumulated weight is at least 3 (`--min-weight`), meaning about 3 frames agree. Runs on the
CPU by default (`--device`): Open3D's CUDA kernels JIT-compile for minutes on RTX 50xx GPUs.
Writes `outputs/<run>_<encoder>/cloud_tsdf/` (`cloud.ply`, `mesh.ply`, `topdown.png`,
`summary.json`). 73 s on room_run1.

`--dovsg DIR` also writes the keyframes in DovSG's `ViewDataset` format: `rgb/`, `point/`
(camera frame, m), `mask/`, `poses/` (4x4 camera-to-world), `metadata.json`, plus
`frame_map.csv` (DovSG index -> run frame). Our world frame is already DovSG's (z up, floor
at z = 0), so DovSG's DROID-SLAM, `transform_pose_with_floor` and ACE steps are skipped.

### Evaluating a cloud (litemap.cloud.evaluate)

There is no 3D ground truth, so the reference is the 2D lidar map drawn with the corrected
poses. Each cloud is cut at lidar height (18 ± 5 cm) and each point is scored by its distance
to the nearest lidar wall.

```bash
python3 -m litemap.cloud.evaluate --run work/data/room_run1/room_run1 --poses outputs/room_run1_slam/poses.csv --cloud odometry=outputs/room_run1_vitl/cloud/cloud.ply --cloud lidar-refined=outputs/room_run1_vitl/cloud_slam/cloud.ply --cloud lidar-refined+TSDF=outputs/room_run1_vitl/cloud_tsdf/cloud.ply --out outputs/room_run1_vitl/eval
```

| room_run1 cloud | median error | within 5 cm | within 15 cm | walls covered |
|---|---|---|---|---|
| wheel-odometry poses | 24.0 cm | 16% | 35% | 16% |
| lidar-corrected poses | 10.0 cm | 34% | 63% | 25% |
| lidar-corrected + TSDF | 6.4 cm | 47% | 73% | 11% |

Caveats: only the slice at lidar height is checked; depth was calibrated on lidar points,
so depth and reference are not fully independent.

### On Great Lakes

This laptop has too little disk space for GPU PyTorch, so the full chain runs as a Slurm job.
From the repo root on Great Lakes:

```bash
sbatch --account=<your_account> scripts/greatlakes-cloud.sbatch room_run1
```

The job runs `setup-rgbd.sh`, then prints the held-out calibration error table, then builds
the cloud. Notes on the partition, `uv add` edits and internet access are at the top of the script.

---

## Camera calibration

The camera intrinsics come from a checkerboard calibration: 640x480, 72 views, RMS
reprojection error 0.88 px. The result is in `config/camera_calibration.yaml` (with lens
distortion), and `fx, fy, cx, cy` are copied into `config/mbot_mount.yaml`, which the
depth code reads.

```bash
# save checkerboard frames from the robot's stream (SPACE to save, q to quit)
python3 -m litemap.camera.capture_images --url tcp://<mbot-ip>:8888
# compute K and distortion (--cols/--rows count INNER corners, --square is in mm)
python3 -m litemap.camera.calibrate_intrinsics --cols 3 --rows 5 --square 40
```

Images go to `work/calib_images/` (git-ignored). The result overwrites
`config/camera_calibration.yaml` and `.npz`. After recalibrating, copy the new
`fx, fy, cx, cy` into the `intrinsics` section of `config/mbot_mount.yaml`.

The camera stream is ffmpeg over TCP at `tcp://<mbot-ip>:8888`, read by
`litemap/camera/stream.py`. Instead of passing `--url` every time, you can set the
robot's address once with `export MBOT_STREAM_URL=tcp://<mbot-ip>:8888`.
`python3 -m litemap.camera.view` is a minimal live viewer and a starting point for
live processing.

---

## Object fingerprinting (DovSG perception)

`src/litemap/perception/fingerprint_image.py` runs DovSG's 2D perception pipeline on one image:
RAM tags, Grounding DINO boxes, NMS, SAM2 masks, and CLIP ViT-H-14 features. DovSG is a
git submodule in `third_party/DovSG` and is not modified.

For each detected object it saves a label, box, confidence, mask, a 1024-d CLIP image
feature (masked crop and plain crop weighted 0.75/0.25) and a CLIP text feature of the
label.

### Requirements

- Linux with an NVIDIA GPU. All four models load onto one GPU and their weights alone are about 7 to 8 GB, so use a card with clearly more than 8 GB (16 GB or more is safe). `--device cpu` works but is slow and needs about 10 GB of RAM.
- Python 3.10 or 3.11 (not 3.12: `supervision==0.14.0` does not support it).
- About 18 GB of disk: 11.5 GB of checkpoints plus the Python environment.

On a **CAEN Windows PC**, run `powershell -ExecutionPolicy Bypass -File scripts\setup-dovsg-caen.ps1`
instead of steps 1–3. It installs Git and uv without admin rights, builds both
environments, and caches the 11 GB of checkpoints on your `N:` drive so later setups copy
them instead of downloading again. It also keeps a copy of itself at
`N:\multisg-cache\setup-dovsg-caen.ps1` for after a profile wipe. Without a compiler, Grounding
DINO's CUDA op can't be built, so `fingerprint_image.py` switches to the pure-PyTorch
version, which still runs on the GPU.

### 1. Get the code

Only the three submodules the perception path needs are fetched, at the commits DovSG pins.

```bash
git clone <this repo> litemap
cd litemap
git submodule update --init
git -C third_party/DovSG submodule update --init third_party/segment-anything-2 third_party/GroundingDINO third_party/recognize-anything
```

### 2. Environment

If a CUDA toolkit is installed, set `CUDA_HOME` first (for example `export CUDA_HOME=/usr/local/cuda`) so GroundingDINO compiles its CUDA op.

```bash
python3 -m venv .venv-dovsg
source .venv-dovsg/bin/activate
python3 -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
cd third_party/DovSG/third_party
python3 -m pip install -e segment-anything-2
python3 -m pip install -e GroundingDINO
python3 -m pip install -r recognize-anything/requirements.txt
python3 -m pip install -e recognize-anything
python3 -m pip install numpy==1.26.4 supervision==0.14.0 open_clip_torch==2.31.0 transformers==4.50.3 open3d scipy matplotlib opencv-python tqdm
cd ../../..
```

The last install line must run last. pip will warn that GroundingDINO wants `supervision>=0.22`; that is expected, DovSG's code uses the 0.14 API.

### 3. Checkpoints

DovSG reads these from fixed paths under `third_party/DovSG/checkpoints`.

```bash
cd third_party/DovSG
mkdir -p checkpoints/GroundingDINO checkpoints/segment-anything-2
huggingface-cli download google-bert/bert-base-uncased config.json model.safetensors tokenizer_config.json tokenizer.json vocab.txt --local-dir checkpoints/bert-base-uncased
huggingface-cli download laion/CLIP-ViT-H-14-laion2B-s32B-b79K open_clip_pytorch_model.bin --local-dir checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K
huggingface-cli download xinyu1205/Recognize_Anything-Tag2Text ram_swin_large_14m.pth --repo-type space --local-dir checkpoints/recognize_anything
wget -P checkpoints/GroundingDINO https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
cp third_party/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py checkpoints/GroundingDINO/
wget -P checkpoints/segment-anything-2 https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
cd ../..
```

If `ram_swin_large_14m.pth` is no longer in that Space, download it from the `xinyu1205/recognize_anything_model` model repo instead.

### 4. Run

```bash
source .venv-dovsg/bin/activate
python3 -c "import torch, sam2, groundingdino, ram, open_clip, supervision, open3d; print(torch.__version__, torch.cuda.is_available(), supervision.__version__)"
python3 src/litemap/perception/fingerprint_image.py path/to/image.jpg
```

The first command should print `2.3.1+cu121 True 0.14.0`. The script can be run from any directory and writes two files to `fingerprints/` (change with `--out`):

- `image.jpg`: the input with boxes, masks and labels drawn on it.
- `image.pkl`: DovSG's `det_res` dict with keys `xyxy`, `confidence`, `class_id`, `mask`, `classes`, `image_feats`, `text_feats`. Row `i` of each array is object `i`; its label is `classes[class_id[i]]`.

```bash
python3 -c "import pickle; d = pickle.load(open('fingerprints/image.pkl', 'rb')); print([d['classes'][i] for i in d['class_id']], d['image_feats'].shape)"
```

Options: `--device cpu`, and `--add_classes "red mug" "stapler"` to add labels that Grounding DINO should always look for (DovSG's own lab-specific list is cleared by default).

### Live and viewing

The perception scripts run in `.venv-dovsg`, so start them by file path as shown, not
with `python3 -m`.

```bash
# fingerprints on the live MBot stream; frames are undistorted with config/camera_calibration.npz
python3 src/litemap/perception/live_fingerprint.py --url tcp://<mbot-ip>:8888
#   s: save the current frame's image + .pkl to fingerprints/live/   q: quit

# every segment of a saved result, one panel per object
python3 src/litemap/perception/view_fingerprints.py fingerprints/image.pkl path/to/image.jpg
```

The live view takes about 2 s per frame on an RTX 2000 Ada.

---

## Roadmap to a scene graph

DovSG already contains everything after perception: fusing detections into 3D objects,
building the graph and updating it. What's missing is the bridge from our runs into
DovSG's input format, plus checking that each stage works on our data. The table below
lists each DovSG stage, with the matching function in
`third_party/DovSG/dovsg/controller.py`.

| # | Stage | DovSG code | What we have | What's left |
|---|---|---|---|---|
| 1 | RGB-D + camera pose per frame | `ViewDataset` (`memory/view_dataset.py`) | export done: `litemap.cloud.fuse --dovsg` (lidar-corrected poses) | Run it through DovSG on CAEN (below) |
| 2 | 2D perception on every frame | `get_semantic_memory` | done (Dec 5), `perception/scene_graph.py`, 5.7 s/frame on the OMEN laptop | |
| 3 | Fuse detections into 3D objects | `get_instances` (`memory/instances/`) | done (Dec 5) | Tune merging: objects are over-split |
| 4 | Build the scene graph | `get_instance_scene_graph` (`memory/scene_graph/`) | done (Dec 5) | Ground truth to score it |
| 5 | Update when the room changes | `update_scene`, `find_need_to_delete_indexes` | nothing yet | Needs relocalization in an existing map (DovSG uses ACE + LightGlue) |
| 6 | Language task planning, navigation, manipulation | `task_planning/`, `navigation/`, `manipulation/` | not planned yet | Decide what we need. Navigation may fit the MBot, but manipulation does not. |

### Scene graph (litemap/perception/scene_graph.py)

Runs DovSG's own memory pipeline on the export from `litemap.cloud.fuse --dovsg`, in the
order `dovsg/controller.py` does: `ViewDataset` -> semantic memory (RAM tags, Grounding DINO
boxes, SAM 2 masks, CLIP features) -> `InstanceProcess` (merge detections across frames,
DovSG Eq. 6) -> `SceneGraphProcesser` (`on` / `inside` / `belong` relations, rooted at the
floor). `Controller` itself is not used, because it also imports the robot, ACE, LightGlue and
GPT task-planning code. DovSG's files are not modified.

```bash
.venv-dovsg/bin/python src/litemap/perception/scene_graph.py --export outputs/room_run1_dovsg --out outputs/room_run1_scene_graph
.venv-dovsg/bin/python src/litemap/perception/query_objects.py outputs/room_run1_scene_graph "office chair" "black tool cabinet"
```

It writes `objects.csv`, `scene_graph.json`, `scene_graph.png`, `objects_topdown.png` and
`objects.ply` (objects coloured, the rest grey), plus DovSG's per-frame detections in
`memory/`. The detections are cached per frame, so a stopped run resumes. `query_objects.py`
ranks objects by CLIP similarity to a text query and writes `queries.csv`.

It runs on an 8 GB GPU with two workarounds, both in our script:
- **RAM runs on the CPU**, because the four models together need more than 8 GB. Detection
  takes about 5.7 s per frame on the OMEN laptop.
- **A SciPy stand-in for `pytorch3d.ops.box3d_overlap`**, the one pytorch3d function DovSG
  uses. pytorch3d needs a CUDA toolkit to build. The stand-in computes the same exact
  oriented-box overlap (checked on boxes with known overlap).

`--resolution` is 0.02 m (DovSG uses 0.01 m with sensor depth; ours is noisier).
`--add-classes` adds labels Grounding DINO always looks for. The default list covers this
lab: chair, table, desk, cabinet, tool cabinet, box, storage bin, trash can, laptop,
monitor, shelf, cart.

**Setting up `.venv-dovsg` on an RTX 50xx GPU (e.g. the OMEN laptop, CUDA driver 13.2).** The
PyTorch 2.3.1 build in [Environment](#2-environment) does not support these GPUs. What worked
on Dec 4:

```bash
uv venv --python 3.11 .venv-dovsg && source .venv-dovsg/bin/activate
export UV_NO_CONFIG=1 SAM2_BUILD_CUDA=0      # ignore the repo's PyTorch-only index; no CUDA build
uv pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
cd third_party/DovSG/third_party
uv pip install -r recognize-anything/requirements.txt
uv pip uninstall kernels                     # breaks every package build with this huggingface_hub
uv pip install setuptools wheel
for p in segment-anything-2 GroundingDINO recognize-anything; do uv pip install --no-build-isolation --no-deps -e $p; done
uv pip install numpy==1.26.4 supervision==0.14.0 open_clip_torch==2.31.0 transformers==4.50.3 \
    hydra-core iopath fairscale timm addict yapf pycocotools open3d scipy matplotlib \
    opencv-python tqdm faiss-cpu scikit-learn networkx alphashape shapely
cd ../../..
```

Then download the checkpoints as in [Checkpoints](#3-checkpoints) (11 GB; RAM is in the
`xinyu1205/recognize_anything_model` repo). Check that `groundingdino`, `sam2` and `ram`
import from outside their folders; if one doesn't, reinstall it with the `-e` line.

### Scene graph on CAEN

The scene graph already runs on the OMEN laptop (Dec 5). CAEN's 16 GB GPU is useful for running
RAM on the GPU (faster) and for trying settings that need more memory. On a CAEN Windows PC:

1. Clone and check out `test`, then run `powershell -ExecutionPolicy Bypass -File
   scripts\setup-dovsg-caen.ps1`. It builds `.venv-dovsg` and caches the 11 GB of checkpoints
   on `N:`. Then install the scene-graph extras into that environment:
   `.venv-dovsg\Scripts\python -m pip install faiss-cpu scikit-learn networkx alphashape shapely`.
2. Copy the data from the OMEN laptop (not in git): `outputs/room_run1_dovsg/` (1.6 GB) and,
   to skip the 40-minute detection step, `outputs/room_run1_scene_graph/memory/semantic_memory/`
   (2.2 GB).
3. Run it (RAM on the GPU):

   ```
   .venv-dovsg\Scripts\python src\litemap\perception\scene_graph.py --export outputs\room_run1_dovsg --out outputs\room_run1_scene_graph --ram-device cuda
   ```

   If the detections were copied in step 2, only the 3D steps run (about 6 minutes). Grounding
   DINO uses its pure-PyTorch path on CAEN (no compiler), and the pytorch3d stand-in is used
   automatically.

### E0: ground truth vs DovSG (one command)

Checks DovSG's objects against a hand-made ground truth of the room and draws the poster and
report figures (`docs/figures/`). There are only two requirements:

- **Data:** the DovSG export and the fused cloud of a recorded run, made with
  `litemap.cloud.fuse --dovsg` (see [TSDF fusion](#tsdf-fusion-and-dovsg-export-litemapcloudfuse)).
  For room_run1 these are `outputs/room_run1_dovsg/` (1.6 GB) and
  `outputs/room_run1_vitl/cloud_tsdf/cloud.ply`. Neither is in git: copy them from the OMEN laptop.
- **Machine:** a GPU with about 16 GB, plus `.venv` (`uv sync`) and `.venv-dovsg`
  ([Scene graph on CAEN](#scene-graph-on-caen) step 1).

```
powershell -ExecutionPolicy Bypass -File scripts\run-e0.ps1     # Windows / CAEN
scripts/run-e0.sh                                               # Linux / Great Lakes
```

The script runs the scene graph with the merge off (about 40 min; the step is skipped if the
output already exists), scores it against `data/room_run1_objects_gt.csv` with
`litemap.tools.score_objects` (match radius 0.5 m), and draws the three figures with
`litemap.tools.gt_figure`. Everything goes to `outputs/room_run1_e0/`. Expected for room_run1:

| | precision | recall | F1 |
|---|---|---|---|
| right place and right name | 0.41 | 0.45 | 0.43 |
| right place, any name | 0.92 | 1.00 | 0.95 |

On the poster: 91% of DovSG's 82 objects are real, 38% get the right name, and 0 of the 20
it called "bin" or "trash can" are bins. The names come from RAM + Grounding DINO; finding
and placing the objects works well.

A fresh detection run on a different GPU or library version can find one object more or
less (81 on the OMEN laptop, 82 on CAEN), so the numbers can move by a point or two.
Starting from the same `objects.csv`, the scores and figures come out identical to
the committed ones; this was checked on Dec 6.

**Merging (E1, off by default).** `--merge-overlap 0.3` joins same-class objects whose
footprints overlap. On room_run1 it cut 82 objects to 53 but lowered F1 from 0.43 to 0.30,
because it also joined objects that are really separate (rows of carts). It stays off.

**A new room.** The ground truth is the one step done by hand, because only a person knows
what is really in the room (about 15 minutes). After a scene-graph run:

```
.venv-dovsg\Scripts\python src\litemap\perception\export_crops.py --memory <out>\scene_graph\memory --pred <out>\scene_graph --export <export> --out outputs\<run>_gt_review\crops
$env:PYTHONPATH="src"; .venv\Scripts\python -m litemap.tools.gt_labeler --run <run folder> --poses <poses.csv> --export <export> --cloud <cloud.ply> --pred <out>\scene_graph --out outputs\<run>_gt_review
```

Open `outputs/<run>_gt_review/index.html`. For each DovSG object, mark it correct, wrong
class, duplicate or not real, and add any objects it missed. Then export the CSV to
`data/<run>_objects_gt.csv` and run `run-e0` with `-Export`, `-Cloud`, `-Gt` and `-Out`
pointing at the new run.

### 1. Export a run in DovSG's format (done Dec 3: `litemap.cloud.fuse --dovsg`)

The notes below were the plan; the conventions were checked against DovSG's code and the
export follows them (camera-frame `point/` in metres, camera-to-world `poses/`, z-up world,
no undistortion).

`ViewDataset` reads one folder per run:

```
<export>/
├── metadata.json       {"w": 640, "h": 480, "K": [9 numbers], "dist_coef": [5], "length": N}
├── rgb/NNNNNN.jpg      photos, numbered 0..N-1 with no gaps
├── point/NNNNNN.npy    per-pixel 3D points (H x W x 3, float32), from calibrated depth + K
├── mask/NNNNNN.npy     per-pixel validity (H x W, bool): depth > 0 and in range
└── poses/NNNNNN.txt    4x4 camera pose, from data.py's T_world_cam
```

A new `src/litemap/scene_graph/export_dovsg.py` could build this from a `Run` and
`outputs/<run>_<encoder>/calibrated/depth_mm/`. Before relying on it, check these against
DovSG's own recorder (`dovsg/scripts/realsense_recorder.py` and `pose_estimation.py`):

- whether `point/` holds camera-frame or world-frame points, and the units
- the direction of the pose (camera-to-world or world-to-camera)
- which axis DovSG treats as up. It aligns its map to the floor in
  `transform_pose_with_floor`, and our world frame is already z-up.
- whether to undistort the photos first. The intrinsics in `mbot_mount.yaml` assume no
  distortion, but `config/camera_calibration.yaml` has distortion coefficients.

### 2. Accuracy we still need

- **Pose:** done for room_run1 (Dec 3): `litemap.slam.scan_match` removed the odometry
  drift. Camera-based SLAM (DROID-SLAM, ORB-SLAM3) is not needed: DovSG runs DROID-SLAM in
  RGB-D mode with real sensor depth, which we don't have. If a longer run drifts, the next
  step is a lidar pose graph with loop closure (e.g. slam_toolbox offline).
- **Depth quality is now the main limit:** wrong depth at object edges ("fans" behind
  objects) and beyond 1.5 m. Ideas, each scored with `litemap.cloud.evaluate`: drop depth
  points behind walls the lidar saw; allow walls beyond 3 m in the TSDF; try depth models
  that take intrinsics (UniDepth, Metric3D v2); score more heights than the lidar slice.
- **Depth beyond about 1.5 m** is around 11% off. Objects far from the robot will be fused
  less reliably, so consider capping range in the export.
- **Mounting:** camera `pitch_deg` (-1°) is marked provisional in
  `config/mbot_mount.yaml`, and lidar x/y = 0 was assumed, not measured.

### Housekeeping

- The intrinsics exist in two files: `config/mbot_mount.yaml` (read by all the depth
  code) and `config/camera_calibration.yaml` (the calibration result). Having
  `mbot_mount.yaml` read the calibration file directly would leave one copy.
- `src/litemap/__init__.py` (the `litemap` command) is still a placeholder that prints
  a greeting.
- `record_room.py`, which records runs on the robot, is not in this repo yet. Adding it
  would keep the recording format and the loaders together.

## Acknowledgement

The perception pipeline is [DovSG](https://github.com/BJHYZJ/DovSG), used unmodified:

```
@ARTICLE{10909193,
  author={Yan, Zhijie and Li, Shufei and Wang, Zuoxu and Wu, Lixiu and Wang, Han and Zhu, Jun and Chen, Lijiang and Liu, Jihong},
  journal={IEEE Robotics and Automation Letters},
  title={Dynamic Open-Vocabulary 3D Scene Graphs for Long-Term Language-Guided Mobile Manipulation},
  year={2025},
  volume={10},
  number={5},
  pages={4252-4259},
  doi={10.1109/LRA.2025.3547643}}
```

Depth comes from [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2).
