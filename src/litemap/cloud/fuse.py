"""TSDF fusion of calibrated depth with lidar-refined poses (Open3D), plus a DovSG export.

Per keyframe (same selection as cloud.build):
    calibrated depth -> trust_mask (range + flying-pixel edge filter, backproject.py)
    -> DovSG's per-frame statistical outlier filter (dovsg/utils/utils.py get_inlier_mask:
       Open3D remove_statistical_outlier, nb_neighbors=30, std_ratio=1.5)
    -> integrated into an Open3D TSDF voxel grid (o3d.t.geometry.VoxelBlockGrid)
The TSDF stores, per voxel, a weighted average signed distance to the surface over every view
that saw it, so depth that one frame gets wrong is outvoted by the frames that agree; surfaces
are extracted only where the accumulated weight is >= --min-weight (about "seen by N frames").

Writes to --out (default <depth root>/cloud_tsdf/):
    cloud.ply      fused surface points (same PLY layout as cloud.build; frames = 0)
    mesh.ply       fused triangle mesh, for viewing (MeshLab / CloudCompare)
    topdown.png    same drift-check figure as cloud.build
    summary.json

With --dovsg DIR, also writes the keyframes in the layout DovSG's ViewDataset reads
(dovsg/memory/view_dataset.py), numbered 000000.. in keyframe order:
    rgb/NNNNNN.jpg      photo
    point/NNNNNN.npy    HxWx3 float32 camera-frame points (m), OpenCV optical frame
    mask/NNNNNN.npy     HxW bool, pixels to use (trust_mask; DovSG applies its own inlier filter)
    poses/NNNNNN.txt    4x4 camera-to-world (T_world_cam), world = odom frame, z up, floor z=0
    metadata.json       w, h, K, dist_coef (zeros: no distortion model), length
    frame_map.csv       DovSG index -> original run frame
DovSG's pose_estimation (DROID-SLAM), transform_pose_with_floor and train_ace are not needed.

  python3 -m litemap.cloud.fuse --run work/data/room_run1/room_run1 --depth outputs/room_run1_vitl \\
      --poses outputs/room_run1_slam/poses.csv --dovsg outputs/room_run1_dovsg
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from litemap.cloud.backproject import backproject, select_keyframes, trust_mask
from litemap.cloud.build import find_depth_dir, topdown, write_ply
from litemap.data import DEFAULT_MOUNT, DEFAULT_RUN, Run, transform


def inlier_mask(pts_cam, mask, nb_neighbors=30, std_ratio=1.5):
    """DovSG's get_inlier_mask: statistical outlier removal over the frame's masked points."""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_cam[mask].astype(np.float64)))
    _, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    out = np.zeros(mask.sum(), bool)
    out[ind] = True
    full = np.zeros_like(mask)
    full[mask] = out
    return full


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(DEFAULT_RUN))
    ap.add_argument("--depth", required=True)
    ap.add_argument("--mount", default=str(DEFAULT_MOUNT))
    ap.add_argument("--poses", default=None, help="refined poses.csv (default: wheel odometry)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dovsg", default=None, help="also export keyframes for DovSG to this folder")
    ap.add_argument("--voxel", type=float, default=0.02, help="TSDF voxel size, m")
    ap.add_argument("--trunc", type=float, default=4.0, help="truncation, in voxels")
    ap.add_argument("--min-weight", type=float, default=3.0,
                    help="extract surface only where accumulated weight >= this")
    ap.add_argument("--zmin", type=float, default=0.10)
    ap.add_argument("--zmax", type=float, default=3.0)
    ap.add_argument("--max-depth", type=float, default=None,
                    help="drop pixels whose CALIBRATED depth is beyond this (m) before "
                         "back-projection, outlier filter, TSDF fusion and the DovSG mask. "
                         "Calibration (litemap.depth.calibrate) is unaffected: it ran earlier "
                         "and still uses far lidar returns as anchors. Default: off (zmax only)")
    ap.add_argument("--edge", type=float, default=1.5)
    ap.add_argument("--min-dist", type=float, default=0.05)
    ap.add_argument("--min-yaw", type=float, default=5.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--device", default="CPU:0",
                    help="Open3D device; CUDA:0 works but its first call JIT-compiles for minutes "
                         "on GPUs newer than the Open3D wheel (e.g. RTX 50xx)")
    a = ap.parse_args()
    zcut = a.zmax if a.max_depth is None else min(a.zmax, a.max_depth)

    run = Run(a.run, a.mount, poses=a.poses)
    depth_dir = find_depth_dir(a.depth)
    out = Path(a.out) if a.out else depth_dir.parent.parent / "cloud_tsdf"
    out.mkdir(parents=True, exist_ok=True)
    h, fy = run.mount.raw["camera"]["z"], run.mount.K[1, 1]
    max_inv_grad = a.edge / (h * fy)

    have = np.array([(depth_dir / f"{int(i):06d}.png").exists() for i in run.idx])
    keys = select_keyframes(run.xyyaw, have & ~run.turning_mask(), a.min_dist, np.deg2rad(a.min_yaw))
    if a.max_frames:
        keys = keys[:a.max_frames]
    print(f"{len(keys)} keyframes, poses: {run.poses_file or 'wheel odometry'}")

    dev = o3d.core.Device(a.device)
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=((1), (1), (3)), voxel_size=a.voxel, block_resolution=16,
        block_count=20000, device=dev)
    K = run.mount.K
    K_t = o3d.core.Tensor(K, o3d.core.float64)

    dv = None
    if a.dovsg:
        dv = Path(a.dovsg)
        for sub in ("rgb", "point", "mask", "poses"):
            (dv / sub).mkdir(parents=True, exist_ok=True)

    lidar, map_rows, kept_px, tot_px, sor_removed, skipped = [], [], 0, 0, 0, []
    for n, k in enumerate(keys):
        i = int(run.idx[k])
        f = run.frame(i)
        d = cv2.imread(str(depth_dir / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        z = d.astype(np.float32) / 1000.0
        z[d == 0] = np.nan
        m = trust_mask(z, a.zmin, zcut, max_inv_grad)
        pts = backproject(z, K)
        m_in = inlier_mask(pts, m) if m.sum() > 50 else m
        sor_removed += int(m.sum() - m_in.sum())
        kept_px += int(m_in.sum())
        tot_px += m.size

        dmm = np.where(m_in, d, 0).astype(np.uint16)
        depth_t = o3d.t.geometry.Image(o3d.core.Tensor(dmm)).to(dev)
        color_t = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(f.rgb))).to(dev)
        extr = o3d.core.Tensor(np.linalg.inv(f.T_world_cam), o3d.core.float64)
        if m_in.sum() >= 50:                         # Open3D aborts on an empty depth image
            blocks = vbg.compute_unique_block_coordinates(depth_t, K_t, extr, 1000.0, zcut,
                                                          a.trunc)
            vbg.integrate(blocks, depth_t, color_t, K_t, K_t, extr, 1000.0, zcut, a.trunc)
        else:
            skipped.append(i)
        lidar.append(transform(f.T_world_robot, f.scan_robot_now)[:, :2])

        if dv is not None:
            name = f"{n:06d}"
            cv2.imwrite(str(dv / "rgb" / f"{name}.jpg"), f.rgb[..., ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            np.save(dv / "point" / f"{name}.npy", np.nan_to_num(pts, nan=0.0).astype(np.float32))
            np.save(dv / "mask" / f"{name}.npy", m)
            np.savetxt(dv / "poses" / f"{name}.txt", f.T_world_cam)
            map_rows.append(dict(dovsg_index=n, frame=i, t=f"{f.t:.3f}"))
        if (n + 1) % 50 == 0 or n + 1 == len(keys):
            print(f"  {n + 1}/{len(keys)} keyframes integrated")

    pcd = vbg.extract_point_cloud(weight_threshold=a.min_weight).to_legacy()
    mesh = vbg.extract_triangle_mesh(weight_threshold=a.min_weight).to_legacy()
    xyz = np.asarray(pcd.points)
    col = np.asarray(pcd.colors)
    rgb = np.clip(col * (255 if col.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
    if len(xyz) == 0:
        raise SystemExit("TSDF produced no surface; try a lower --min-weight")
    write_ply(out / "cloud.ply", xyz, rgb, np.zeros(len(xyz), np.int64))
    o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh)
    topdown(out / "topdown.png", xyz, rgb, np.vstack(lidar), run.xyyaw[keys, :2], a.voxel)

    low = xyz[np.abs(xyz[:, 2]) < 0.2, 2]
    floor_z = float("nan")
    if len(low):
        hist, edges = np.histogram(low, bins=40, range=(-0.2, 0.2))
        peak = edges[np.argmax(hist)] + 0.005
        floor_z = float(np.median(low[np.abs(low - peak) < 0.02]))
    summ = dict(
        run=str(run.root), depth=str(depth_dir),
        poses=str(run.poses_file) if run.poses_file else "wheel odometry",
        method="Open3D VoxelBlockGrid TSDF; per-frame DovSG statistical outlier filter "
               "(nb_neighbors=30, std_ratio=1.5)",
        params=dict(voxel=a.voxel, trunc_voxels=a.trunc, min_weight=a.min_weight, zmin=a.zmin,
                    zmax=a.zmax, max_depth=a.max_depth, edge=a.edge, min_dist=a.min_dist, min_yaw_deg=a.min_yaw),
        keyframes=len(keys), pixels_kept_frac=kept_px / tot_px,
        outlier_filter_removed_px=sor_removed, skipped_empty_frames=skipped, points=int(len(xyz)),
        mesh_triangles=int(len(mesh.triangles)), floor_z_mode_m=floor_z,
        extent_m=dict(min=xyz.min(0).round(2).tolist(), max=xyz.max(0).round(2).tolist()),
    )
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(f"{len(xyz)} points, {len(mesh.triangles)} triangles; floor {floor_z:+.3f} m; "
          f"outlier filter removed {sor_removed} px")
    print(f"wrote {out}/cloud.ply, mesh.ply, topdown.png, summary.json")

    if dv is not None:
        H, W = run.frame(int(run.idx[keys[0]]), load_rgb=True).rgb.shape[:2]
        (dv / "metadata.json").write_text(json.dumps(dict(
            w=W, h=H, K=K.reshape(-1).tolist(), dist_coef=[0.0] * 5, length=len(keys),
            source_run=str(run.root), poses=summ["poses"],
            note="exported by litemap.cloud.fuse; point/ = calibrated Depth Anything V2 "
                 "ViT-L, camera optical frame (m); poses/ = camera-to-world"), indent=2))
        with open(dv / "frame_map.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(map_rows[0]))
            w.writeheader()
            w.writerows(map_rows)
        shutil.copy(out / "cloud.ply", dv / "tsdf_cloud.ply")
        print(f"wrote DovSG export: {dv} ({len(keys)} frames)")


if __name__ == "__main__":
    main()
