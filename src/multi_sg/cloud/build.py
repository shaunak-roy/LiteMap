"""Fuse a recorded run into one 3D point cloud using calibrated depth + odometry poses.

For each keyframe:
    calibrated depth (mm PNG)  -> metres
    trust_mask                 -> keep pixels in [zmin, zmax] that are not on a depth edge
    backproject                -> points in the camera frame
    T_world_cam (odometry)     -> points in the world frame (z up, floor at z = 0)
then all points are averaged into voxels (--voxel), and a voxel is kept only if at least
--min-frames different keyframes saw it (monocular depth noise rarely repeats across views).

Poses are wheel odometry as recorded, unless --poses gives refined ones (multi_sg.slam.scan_match
poses.csv). Check topdown.png: if the red lidar points show doubled or smeared walls, the poses
have drifted and need refining before this cloud is used downstream.

Writes to --out (default <depth root>/cloud/, or <depth root>/cloud_slam/ with --poses):
    cloud.ply       x y z (m, world frame), red green blue, frames (keyframes that saw it)
    topdown.png     left: cloud from above in colour; right: cloud obstacles (grey) vs lidar
                    (red) with the odometry path (blue) - the drift check
    keyframes.csv   frames used, their pose and how many points each added
    summary.json    parameters and counts

  python3 -m multi_sg.cloud.build --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl
  python3 -m multi_sg.cloud.build --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl \
      --poses outputs/room_run1_slam/poses.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from multi_sg.cloud.backproject import backproject, select_keyframes, trust_mask
from multi_sg.data import DEFAULT_MOUNT, DEFAULT_RUN, Run, transform

OFF = 1 << 20                     # voxel index offset so keys are non-negative (21 bits/axis)


# ------------------------------------------------------------------ voxel accumulation
def voxel_keys(pts, voxel):
    ijk = np.floor(pts / voxel).astype(np.int64) + OFF
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def reduce_voxels(keys, xyz_sum, rgb_sum, n_pts, n_frames):
    """Merge rows with the same voxel key by summing every column."""
    u, inv = np.unique(keys, return_inverse=True)
    out = [u]
    for col in (xyz_sum, rgb_sum, n_pts, n_frames):
        acc = np.zeros((len(u),) + col.shape[1:], col.dtype)
        np.add.at(acc, inv, col)
        out.append(acc)
    return out


class VoxelGrid:
    """Running per-voxel sums: point xyz, colour, point count, and number of frames."""

    def __init__(self, voxel):
        self.voxel = voxel
        self.parts = []
        self.merged = None

    def add_frame(self, pts, rgb):
        keys = voxel_keys(pts, self.voxel)
        ones = np.ones(len(keys), np.int64)
        # summed within this frame first, so each voxel counts this frame once
        k, xyz, col, n, _ = reduce_voxels(keys, pts.astype(np.float64), rgb.astype(np.float64),
                                          ones, ones)
        self.parts.append((k, xyz, col, n, np.ones(len(k), np.int64)))
        if len(self.parts) >= 25:
            self._merge()

    def _merge(self):
        rows = self.parts + ([self.merged] if self.merged is not None else [])
        self.merged = reduce_voxels(*(np.concatenate(c) for c in zip(*rows)))
        self.parts = []

    def result(self, min_frames):
        """(xyz centroid, rgb uint8, frames) for voxels seen by >= min_frames keyframes."""
        self._merge()
        _, xyz, col, n, nf = self.merged
        keep = nf >= min_frames
        n = n[keep][:, None]
        return ((xyz[keep] / n).astype(np.float32),
                np.clip(np.rint(col[keep] / n), 0, 255).astype(np.uint8),
                nf[keep])


# ------------------------------------------------------------------ outputs
def write_ply(path, xyz, rgb, frames):
    v = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                  ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                                  ("frames", "<u2")])
    v["x"], v["y"], v["z"] = xyz.T
    v["red"], v["green"], v["blue"] = rgb.T
    v["frames"] = np.minimum(frames, 65535)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(v)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "property ushort frames\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(v.tobytes())


def topdown(path, xyz, rgb, lidar_xy, path_xy, voxel, px_per_m=100, obstacle_z=(0.05, 1.5)):
    """Two bird's-eye panels (world x right, y up): the cloud in colour, and the cloud's
    obstacles (grey) against the lidar (red, drawn on top) and the odometry path (blue)."""
    allxy = np.vstack([xyz[:, :2], lidar_xy, path_xy])
    lo, hi = allxy.min(0) - 0.2, allxy.max(0) + 0.2
    s = min(px_per_m, 2000 / max(hi - lo))                # cap the panel at 2000 px
    W, H = (np.ceil((hi - lo) * s).astype(int) + 2)
    blk = max(1, int(round(voxel * s)))                   # a voxel's size in pixels

    def px(p):
        return (np.clip(np.round((p[:, 0] - lo[0]) * s).astype(int), 0, W - 1),
                np.clip(np.round((hi[1] - p[:, 1]) * s).astype(int), 0, H - 1))

    def paint(img, c, r, colour):
        for dy in range(blk):
            for dx in range(blk):
                img[np.minimum(r + dy, H - 1), np.minimum(c + dx, W - 1)] = colour

    left = np.full((H, W, 3), 255, np.uint8)
    order = np.argsort(xyz[:, 2])                         # higher points drawn on top
    c, r = px(xyz[order])
    paint(left, c, r, rgb[order][:, ::-1])                # RGB -> BGR for OpenCV

    right = np.full((H, W, 3), 255, np.uint8)
    obst = (xyz[:, 2] > obstacle_z[0]) & (xyz[:, 2] < obstacle_z[1])
    c, r = px(xyz[obst])
    paint(right, c, r, (150, 150, 150))
    c, r = px(lidar_xy)
    right[r, c] = (0, 0, 220)
    pts = np.stack(px(path_xy), 1).astype(np.int32)
    cv2.polylines(right, [pts], False, (220, 90, 0), 1, cv2.LINE_AA)
    cv2.circle(right, tuple(int(x) for x in pts[0]), 4, (0, 160, 0), -1)  # start

    for img, text in ((left, "cloud from above (colour)"),
                      (right, "grey: cloud obstacles  red: lidar  blue: robot path")):
        for col, th in (((255, 255, 255), 3), ((0, 0, 0), 1)):
            cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, th, cv2.LINE_AA)
    bar = int(round(s))                                   # 1 m scale bar
    cv2.line(right, (6, H - 10), (6 + bar, H - 10), (0, 0, 0), 2)
    cv2.putText(right, "1 m", (10 + bar, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    sep = np.zeros((H, 3, 3), np.uint8)
    cv2.imwrite(str(path), np.hstack([left, sep, right]))


# ------------------------------------------------------------------ main
def find_depth_dir(p):
    """Accept outputs/<run>_<enc>, its calibrated/ folder, or calibrated/depth_mm itself."""
    p = Path(p)
    for cand in (p / "calibrated" / "depth_mm", p / "depth_mm", p):
        if cand.is_dir() and any(cand.glob("*.png")):
            if cand.parent.name != "calibrated":
                print(f"warning: {cand} is not inside calibrated/ - raw network depth is "
                      "~2x off up close and will give a distorted cloud")
            return cand
    raise SystemExit(f"no depth PNGs found under {p}")


def load_calib_params(depth_dir):
    f = depth_dir.parent / "calib_params.csv"
    if not f.is_file():
        return {}
    with open(f) as fh:
        return {int(r["frame"]): r for r in csv.DictReader(fh)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(DEFAULT_RUN), help="run folder (frames/, frames.csv, scans/)")
    ap.add_argument("--depth", required=True,
                    help="outputs/<run>_<encoder> (uses calibrated/depth_mm inside)")
    ap.add_argument("--mount", default=str(DEFAULT_MOUNT))
    ap.add_argument("--poses", default=None,
                    help="refined poses CSV (i, x, y, yaw), e.g. outputs/<run>_slam/poses.csv; "
                         "default: wheel odometry from frames.csv")
    ap.add_argument("--out", default=None, help="default: <depth root>/cloud (cloud_slam with --poses)")
    ap.add_argument("--voxel", type=float, default=0.02, help="voxel size, m")
    ap.add_argument("--zmin", type=float, default=0.10, help="nearest depth kept, m")
    ap.add_argument("--zmax", type=float, default=3.0,
                    help="farthest depth kept, m (calibrated depth is ~11%% off past 1.5 m)")
    ap.add_argument("--edge", type=float, default=1.5,
                    help="drop pixels whose inverse-depth slope is steeper than EDGE x the "
                         "floor's (see backproject.edge_mask)")
    ap.add_argument("--min-dist", type=float, default=0.05, help="keyframe every N m moved")
    ap.add_argument("--min-yaw", type=float, default=5.0, help="... or every N degrees turned")
    ap.add_argument("--min-frames", type=int, default=2,
                    help="keep voxels seen by at least this many keyframes")
    ap.add_argument("--keep-turning", action="store_true",
                    help="also use frames taken while turning (blur, photo/pose timing)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N keyframes (testing)")
    a = ap.parse_args()

    run = Run(a.run, a.mount, poses=a.poses)
    depth_dir = find_depth_dir(a.depth)
    out = Path(a.out) if a.out else depth_dir.parent.parent / ("cloud_slam" if a.poses else "cloud")
    out.mkdir(parents=True, exist_ok=True)
    calib = load_calib_params(depth_dir)

    h, fy = run.mount.raw["camera"]["z"], run.mount.K[1, 1]
    max_inv_grad = a.edge / (h * fy)

    have = np.array([(depth_dir / f"{int(i):06d}.png").exists() for i in run.idx])
    turning = run.turning_mask()
    allowed = have & (a.keep_turning | ~turning)
    keys = select_keyframes(run.xyyaw, allowed, a.min_dist, np.deg2rad(a.min_yaw))
    if a.max_frames:
        keys = keys[:a.max_frames]
    print(f"{len(run)} frames, {have.sum()} with depth, {(have & turning).sum()} turning"
          f"{' (kept)' if a.keep_turning else ' (skipped)'} -> {len(keys)} keyframes")
    if len(keys) == 0:
        raise SystemExit("no keyframes")

    grid = VoxelGrid(a.voxel)
    lidar, rows, total_px = [], [], 0
    for n, k in enumerate(keys):
        i = int(run.idx[k])
        f = run.frame(i)
        d = cv2.imread(str(depth_dir / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        if d is None or d.shape != f.rgb.shape[:2]:
            raise SystemExit(f"frame {i}: depth {None if d is None else d.shape} "
                             f"does not match photo {f.rgb.shape[:2]}")
        z = d.astype(np.float32) / 1000.0
        z[d == 0] = np.nan
        m = trust_mask(z, a.zmin, a.zmax, max_inv_grad)
        pts_world = transform(f.T_world_cam, backproject(z, f.K)[m])
        grid.add_frame(pts_world, f.rgb[m])
        lidar.append(transform(f.T_world_robot, f.scan_robot_now)[:, :2])
        total_px += m.size
        c = calib.get(i, {})
        rows.append(dict(frame=i, x=f.pose[0], y=f.pose[1], yaw_deg=np.rad2deg(f.pose[2]),
                         points=int(m.sum()), valid_depth=int(np.isfinite(z).sum()),
                         calib_method=c.get("method", ""), calib_borrowed=c.get("borrowed", "")))
        if (n + 1) % 50 == 0 or n + 1 == len(keys):
            print(f"  {n + 1}/{len(keys)} keyframes")

    xyz, rgb, nf = grid.result(a.min_frames)
    _, _, _, _, nf_all = grid.merged
    if len(xyz) == 0:
        raise SystemExit("no voxels left; try --min-frames 1")
    write_ply(out / "cloud.ply", xyz, rgb, nf)
    path_xy = run.xyyaw[keys, :2]
    topdown(out / "topdown.png", xyz, rgb, np.vstack(lidar), path_xy, a.voxel)
    with open(out / "keyframes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # floor check: the most common height among low voxels should be ~0 (world floor = z 0)
    low = xyz[np.abs(xyz[:, 2]) < 0.2, 2]
    floor_z = float("nan")
    if len(low):
        hist, edges = np.histogram(low, bins=40, range=(-0.2, 0.2))
        peak = edges[np.argmax(hist)] + 0.005
        floor_z = float(np.median(low[np.abs(low - peak) < 0.02]))
    kept_px = sum(r["points"] for r in rows)
    summ = dict(
        run=str(run.root), depth=str(depth_dir), poses=str(run.poses_file) if run.poses_file else "wheel odometry (no SLAM)",
        params=dict(voxel=a.voxel, zmin=a.zmin, zmax=a.zmax, edge=a.edge,
                    max_inv_grad=max_inv_grad, min_dist=a.min_dist, min_yaw_deg=a.min_yaw,
                    min_frames=a.min_frames, keep_turning=a.keep_turning),
        keyframes=len(keys), pixels_kept_frac=kept_px / total_px,
        voxels_total=int(len(nf_all)), voxels_kept=int(len(xyz)),
        voxels_kept_frac=len(xyz) / len(nf_all),
        borrowed_calibration=sum(r["calib_borrowed"] == "1" for r in rows),
        floor_z_mode_m=floor_z,
        extent_m=dict(min=xyz.min(0).round(2).tolist(), max=xyz.max(0).round(2).tolist()),
    )
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(f"kept {100 * summ['pixels_kept_frac']:.0f}% of pixels; "
          f"{len(xyz)} of {len(nf_all)} voxels seen by >= {a.min_frames} keyframes")
    print(f"floor height (mode of low voxels): {floor_z:+.3f} m  (should be ~0)")
    print(f"extent: {summ['extent_m']['min']} .. {summ['extent_m']['max']} m")
    print(f"wrote {out}/cloud.ply, topdown.png, keyframes.csv, summary.json")


if __name__ == "__main__":
    main()
