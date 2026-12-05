# Handoff: where the project stands (Dec 5, 2026)

Read this first in a new session (e.g. Claude Code on CAEN). Then read the README "Progress log"
and `experiments/LOG.md` (E001–E004: every result with the command that made it). The chat that
produced this work stays on the OMEN laptop; nothing here depends on it.

## The pipeline (all on branch `test`)

Run from the repo root. The main env is `.venv` (`source .venv/bin/activate`); the DovSG steps run
in `.venv-dovsg`, by file path.

| # | Step | Command | Output |
|---|---|---|---|
| 0 | Depth + per-frame calibration (done Nov) | `scripts/setup-rgbd.sh room_run1` | `outputs/room_run1_vitl/calibrated/` |
| 1 | Lidar pose correction | `python3 -m multi_sg.slam.scan_match --run work/data/room_run1/room_run1 --out outputs/room_run1_slam` | `poses.csv`, `compare.png` |
| 2 | Simple cloud (optional) | `python3 -m multi_sg.cloud.build --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl --poses outputs/room_run1_slam/poses.csv` | `outputs/room_run1_vitl/cloud_slam/` |
| 3 | TSDF cloud + DovSG export | `python3 -m multi_sg.cloud.fuse --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl --poses outputs/room_run1_slam/poses.csv --dovsg outputs/room_run1_dovsg` | `cloud_tsdf/`, `outputs/room_run1_dovsg/` |
| 4 | Cloud accuracy vs lidar | `python3 -m multi_sg.cloud.evaluate --run work/data/room_run1/room_run1 --poses outputs/room_run1_slam/poses.csv --cloud odometry=outputs/room_run1_vitl/cloud/cloud.ply --cloud lidar-refined=outputs/room_run1_vitl/cloud_slam/cloud.ply --cloud lidar-refined+TSDF=outputs/room_run1_vitl/cloud_tsdf/cloud.ply --out outputs/room_run1_vitl/eval` | `comparison.png`, `metrics.json` |
| 5 | DovSG scene graph | `.venv-dovsg/bin/python src/multi_sg/perception/scene_graph.py --export outputs/room_run1_dovsg --out outputs/room_run1_scene_graph` (add `--ram-device cuda` on a 16 GB GPU) | `objects.csv`, `scene_graph.png/json`, `objects_topdown.png`, `objects_points.npz` |
| 6 | Text queries | `.venv-dovsg/bin/python src/multi_sg/perception/query_objects.py outputs/room_run1_scene_graph "office chair" "black tool cabinet"` | `queries.csv` |
| 7 | Objects vs lidar | `python3 -m multi_sg.cloud.evaluate --run work/data/room_run1/room_run1 --poses outputs/room_run1_slam/poses.csv --objects outputs/room_run1_scene_graph --out outputs/room_run1_scene_graph/eval` | `objects_lidar.csv` |
| 8 | Posters | `python3 poster/build_poster.py` | `poster/poster.pdf` (48x36), `poster/poster_portrait.pdf` (36x48) |

Times on the OMEN laptop (RTX 5050 8 GB): step 1 23 s, step 3 73 s, step 5 about 40 min for
detection (cached per frame) plus 6 min for the 3D steps.

## Code added Dec 3–5 (everything else predates it)

- `src/multi_sg/slam/scan_match.py`: lidar pose correction
- `src/multi_sg/cloud/fuse.py`: TSDF + DovSG outlier filter + DovSG export
- `src/multi_sg/cloud/evaluate.py`: clouds and objects scored against the lidar map
- `src/multi_sg/perception/scene_graph.py`: DovSG memory pipeline (RAM on CPU, SciPy stand-in for
  `pytorch3d.ops.box3d_overlap`, drops wheel/tire/ceiling/pillar/beam)
- `src/multi_sg/perception/query_objects.py`: CLIP text query -> objects
- `poster/build_poster.py`: both posters, numbers read from `outputs/`
- changed: `cloud/build.py` and `data.py` (`--poses`), `pyproject.toml`/`uv.lock` (`open3d`)
- docs: `docs/interim-results.md`, `docs/poster-notes.md`, `experiments/LOG.md`, README

## Results to date (room_run1)

- Poses: odometry drift up to 1.01 m / 41.6° removed; wall cells 111,946 -> 44,855.
- Cloud at lidar height: median error 24.0 cm (odometry) -> 10.0 cm (lidar poses) -> 6.4 cm (TSDF,
  11% wall coverage).
- Scene graph: 81 objects, 18 classes, 11 object-on-object relations; 39 of 62 objects at lidar
  height confirmed by the lidar; CLIP queries right for 4 of 6.

## Not in git (copy by hand to another machine)

| What | Size | Needed for |
|---|---|---|
| `work/data/room_run1/` | ~180 MB | steps 1–4, 7 |
| `outputs/room_run1_vitl/` (depth, clouds, eval) | ~1 GB with depth | steps 2–4, 8 |
| `outputs/room_run1_slam/` | <1 MB | steps 2–4, 7, 8 |
| `outputs/room_run1_dovsg/` | 1.6 GB | step 5 |
| `outputs/room_run1_scene_graph/memory/semantic_memory/` | 2.2 GB | skips 40 min of step 5 |
| `poster/figures/um_logo.png` | small | posters with the logo |
| `third_party/DovSG/checkpoints/` | 11 GB | step 5 (or re-download, README "Checkpoints") |

On CAEN: setup per README "Scene graph on CAEN" (`scripts\setup-dovsg-caen.ps1` + five extra pip
packages).

## Next, in order of value

1. **E0 ground truth (needs a person who knows the room).** List the real objects (class + x, y in
   the lidar map frame; read positions off `outputs/room_run1_vitl/eval/reference.png`) into
   `data/room_run1_objects_gt.csv`. Then write a small scorer: match `objects.csv` to it by class
   and distance (e.g. 0.5 m), report precision, recall, mean position error. This is what the
   proposal feedback asked to prioritise.
2. **Over-splitting:** merge objects of the same class whose footprints overlap, after
   `get_instances` in `scene_graph.py`; rerun step 5 (6 min with the cache) and steps 7–8.
3. **Better depth:** try UniDepth or Metric3D v2, or drop depth points behind lidar walls in
   `fuse.py`; score with step 4.
4. **E1 (two robots):** not started.

## Gotchas

- Run DovSG scripts with `.venv-dovsg/bin/python <file>`, not `python3 -m`.
- In `.venv-dovsg`, `uv pip` needs `UV_NO_CONFIG=1` (the repo's PyTorch-only index otherwise
  breaks installs), and the `kernels` package must stay uninstalled.
- Laptop disk was ~5 GB free on Dec 5: don't delete checkpoints or caches before the poster is
  printed.
- Commands in docs and replies: write them as `python3 ...`, one per line.
