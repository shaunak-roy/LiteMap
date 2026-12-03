"""Synthetic end-to-end test for multi_sg.cloud.build.

Room: walls x = -2 / +2, y = -1.5 / +1.5, floor z = 0, and a box x in [0.6, 1.0],
y in [-0.2, 0.2], z in [0, 0.3]. The robot drives a loop; depth and lidar are rendered
exactly from the mount + odometry poses, then written in the run / calibrated-depth format.
"""
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from multi_sg.data import Mount, pose2d_T, transform

root = Path(sys.argv[1])
blur = len(sys.argv) > 2 and sys.argv[2] == "blur"
run_dir, dep_dir = root / "run", root / "out" / "calibrated" / "depth_mm"
for p in (run_dir / "frames", run_dir / "scans", dep_dir):
    p.mkdir(parents=True, exist_ok=True)

m = Mount.load()
K, W, H = m.K, 640, 480
BOX_LO, BOX_HI = np.array([1.2, -0.2, 0.0]), np.array([1.6, 0.2, 0.3])
ROOM_LO, ROOM_HI = np.array([-2.0, -1.5, 0.0]), np.array([2.0, 1.5, 3.0])


def raycast(o, d):
    """Distance t along rays d from origin o to the first hit (room inside + box outside)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        # room: exit distance of the inside box
        t1 = (ROOM_LO - o) / d
        t2 = (ROOM_HI - o) / d
        t_room = np.nanmin(np.where(np.maximum(t1, t2) > 0, np.maximum(t1, t2), np.inf), 1)
        # box: slab entry distance
        b1 = (BOX_LO - o) / d
        b2 = (BOX_HI - o) / d
        tmin = np.nanmax(np.minimum(b1, b2), 1)
        tmax = np.nanmin(np.maximum(b1, b2), 1)
    hit = (tmax >= tmin) & (tmin > 0)
    return np.where(hit, np.minimum(tmin, t_room), t_room)


uu, vv = np.meshgrid(np.arange(W), np.arange(H))
rays_cam = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)], -1).reshape(-1, 3)

# a loop around the box, facing along the path
n = 120
s = np.linspace(0, 2 * np.pi, n, endpoint=False)
xs, ys = -0.3 + 1.2 * np.cos(s), 0.9 * np.sin(s)
yaws = np.arctan2(0.9 * np.cos(s), -1.2 * np.sin(s))
rows = []
for i in range(n):
    T_wr = pose2d_T(xs[i], ys[i], yaws[i])
    T_wc = T_wr @ m.T_robot_cam
    d_world = rays_cam @ T_wc[:3, :3].T            # z-component in camera = 1 -> t is Z
    Z = raycast(T_wc[:3, 3], d_world).reshape(H, W)
    if blur:  # Depth-Anything-like edge blur: smear inverse depth across boundaries
        Z = 1.0 / cv2.GaussianBlur(1.0 / Z, (0, 0), 2.5)
    cv2.imwrite(str(dep_dir / f"{i:06d}.png"), np.clip(np.rint(Z * 1000), 0, 65535).astype(np.uint16))
    # photo: colour by surface so it is visible in the cloud
    P = transform(T_wc, (rays_cam * Z.reshape(-1, 1)))
    col = np.full((len(P), 3), 200, np.uint8)
    col[P[:, 2] < 0.01] = (90, 140, 90)                                     # floor green
    onbox = np.all((P > BOX_LO - 0.01) & (P < BOX_HI + 0.01), 1)
    col[onbox] = (40, 40, 200)                                              # box red (BGR)
    cv2.imwrite(str(run_dir / "frames" / f"{i:06d}.jpg"), col.reshape(H, W, 3))
    # lidar
    ang = np.linspace(-np.pi, np.pi, 720, endpoint=False)
    T_wl = T_wr @ m.T_robot_lidar
    dl = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], 1) @ T_wl[:3, :3].T
    rng = raycast(T_wl[:3, 3], dl)
    np.savez(run_dir / "scans" / f"{i:06d}.npz", ranges=rng.astype(np.float32), angles=ang.astype(np.float32), t=float(i))
    rows.append(dict(i=i, t=float(i), file=f"{i:06d}.jpg", x=xs[i], y=ys[i], yaw=yaws[i], scan_dt=0.0))
with open(run_dir / "frames.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(run_dir / "info.txt").write_text("synthetic\n")


def surface_dist(P):
    """Distance of each point to the nearest true surface."""
    d = np.stack([np.abs(P[:, 0] - ROOM_LO[0]), np.abs(P[:, 0] - ROOM_HI[0]),
                  np.abs(P[:, 1] - ROOM_LO[1]), np.abs(P[:, 1] - ROOM_HI[1]),
                  np.abs(P[:, 2])], 1).min(1)
    # box: distance to the box surface
    q = np.maximum(BOX_LO - P, 0) + np.maximum(P - BOX_HI, 0)
    outside = np.linalg.norm(q, axis=1)
    inside = np.min(np.concatenate([P - BOX_LO, BOX_HI - P], 1), 1)
    dbox = np.where(np.all((P >= BOX_LO) & (P <= BOX_HI), 1), np.abs(inside), outside)
    return np.minimum(d, dbox)


def read_ply(p):
    data = p.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    v = np.frombuffer(data[end:], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                         ("r", "u1"), ("g", "u1"), ("b", "u1"), ("f", "<u2")])
    return np.stack([v["x"], v["y"], v["z"]], 1)


for edge in (["--edge", "1.5"], ["--edge", "1e9"]):
    out = root / f"cloud_edge{edge[1]}"
    r = subprocess.run([sys.executable, "-m", "multi_sg.cloud.build", "--run", str(run_dir),
                        "--depth", str(root / "out"), "--out", str(out), *edge],
                       capture_output=True, text=True)
    print(r.stdout[-800:], r.stderr[-2000:])
    P = read_ply(out / "cloud.ply")
    dist = surface_dist(P.astype(np.float64))
    print(f"edge {edge[1]:>4}: {len(P)} voxels, median dist to true surface {100 * np.median(dist):.2f} cm, "
          f"p99 {100 * np.percentile(dist, 99):.2f} cm, >5 cm off: {100 * np.mean(dist > 0.05):.2f}%")
