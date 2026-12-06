"""Odometry vs lidar-corrected path, and loop-closure drift.

Drift = final pose minus start pose, for the odometry and the corrected path. When the robot
ends where it started, both should be ~0. As an independent check (no path in between), the
last scan is aligned directly to the first scan with 2D point-to-point ICP: that gives the
true start-to-end offset, which the corrected final pose should match.

    python3 -m litemap.tools.path_drift --run data/small_run1 --poses outputs/small_run1_slam/poses.csv --out outputs/small_run1_slam
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from litemap.data import DEFAULT_MOUNT, Run, transform, wrap


def icp2d(src, dst, iters=60, max_d=0.3):
    """Align src (N,2) onto dst (M,2); returns (R 2x2, t 2), dst ~ R @ src + t."""
    def nn(q):  # brute force: scans are a few hundred points
        d2 = ((q[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        return np.sqrt(d2[np.arange(len(q)), j]), j

    R, t = np.eye(2), np.zeros(2)
    for _ in range(iters):
        p = src @ R.T + t
        d, j = nn(p)
        ok = d < max_d
        a, b = p[ok], dst[j[ok]]
        ma, mb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
        dR = Vt.T @ U.T
        if np.linalg.det(dR) < 0:
            Vt[-1] *= -1
            dR = Vt.T @ U.T
        R, t = dR @ R, dR @ (t - ma) + mb
    d, _ = nn(src @ R.T + t)
    return R, t, float(np.median(d)), float(np.mean(d < 0.03))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--mount", default=str(DEFAULT_MOUNT))
    ap.add_argument("--poses", required=True, help="scan_match.py poses.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None)
    a = ap.parse_args()

    with open(a.poses) as fh:
        rows = list(csv.DictReader(fh))
    odo = np.array([[float(r["odom_x"]), float(r["odom_y"]), float(r["odom_yaw"])] for r in rows])
    cor = np.array([[float(r["x"]), float(r["y"]), float(r["yaw"])] for r in rows])
    idx = [int(r["i"]) for r in rows]

    def drift(p):
        d = p[-1] - p[0]
        return {"xy_m": float(np.hypot(d[0], d[1])), "dx_m": float(d[0]), "dy_m": float(d[1]),
                "yaw_deg": float(np.rad2deg(wrap(d[2])))}

    run = Run(a.run, a.mount)
    T_rl = run.mount.T_robot_lidar
    _, p0 = run.scan(idx[0])
    _, p1 = run.scan(idx[-1])
    s0 = transform(T_rl, p0)[:, :2]
    s1 = transform(T_rl, p1)[:, :2]
    R, t, med, frac = icp2d(s1, s0)
    icp = {"xy_m": float(np.hypot(*t)), "dx_m": float(t[0]), "dy_m": float(t[1]),
           "yaw_deg": float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0]))),
           "residual_median_m": med, "inliers_3cm": frac}
    length = float(np.sum(np.hypot(*np.diff(cor[:, :2], axis=0).T)))

    res = {"frames": len(rows), "first_frame": idx[0], "last_frame": idx[-1], "path_length_m": length,
           "drift_odometry": drift(odo), "drift_corrected": drift(cor),
           "first_vs_last_scan_icp": icp}
    res["corrected_vs_icp_m"] = float(np.hypot(res["drift_corrected"]["dx_m"] - icp["dx_m"],
                                               res["drift_corrected"]["dy_m"] - icp["dy_m"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot(odo[:, 0], odo[:, 1], color="#c0392b", lw=1.4, label="wheel odometry")
    ax.plot(cor[:, 0], cor[:, 1], color="#1f6fb4", lw=1.4, label="lidar-corrected")
    ax.plot(0, 0, "o", color="#2a9d3a", ms=9, label="start", zorder=5)
    ax.plot(*odo[-1, :2], "s", color="#c0392b", ms=8, label="end (odometry)", zorder=5)
    ax.plot(*cor[-1, :2], "s", color="#1f6fb4", ms=8, label="end (corrected)", zorder=5)
    do, dc = res["drift_odometry"], res["drift_corrected"]
    ax.set_title(f"{a.label or Path(a.run).name}: path {length:.1f} m\n"
                 f"end-start drift: odometry {do['xy_m']*100:.0f} cm / {do['yaw_deg']:+.1f}°,"
                 f"  corrected {dc['xy_m']*100:.0f} cm / {dc['yaw_deg']:+.1f}°", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out / "path.png", dpi=160)
    print(json.dumps(res, indent=2))
    print(f"wrote {out}/path.png, drift.json")


if __name__ == "__main__":
    main()
