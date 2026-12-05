"""Score depth point clouds against a lidar reference map, and draw the result figures.

There is no 3D ground truth for a recorded run. The most accurate geometry we have is the 2D
lidar: real metric ranges, placed with the lidar-refined poses (multi_sg.slam.scan_match). So
the reference is the lidar map at lidar height, and each cloud is sliced at the same height
(lidar z +- --band) and compared in 2D:
    accuracy      distance from each cloud point in the slice to the nearest reference wall
    completeness  fraction of reference wall cells with a cloud point within --tol
Caveats: this checks only the slice at lidar height, not the full 3D shape; and depth was
calibrated per frame on lidar anchors, so the two are not fully independent.

With --objects <scene graph dir> (multi_sg/perception/scene_graph.py output), also checks each
scene-graph object against the lidar: an object that reaches the lidar plane (has points in
the slice) is "confirmed" if any of those points lies within --tol of a lidar wall cell.
Objects entirely above or below the plane cannot be checked this way.

Writes to --out:
    reference.png    the reference map (lidar + refined poses)
    comparison.png   reference vs each cloud's slice, coloured by error, plus error curves
    metrics.json
    objects_lidar.csv  (with --objects) per object: points in the slice, distance, confirmed

  python3 -m multi_sg.cloud.evaluate --run work/data/room_run1/room_run1 \\
      --poses outputs/room_run1_slam/poses.csv \\
      --cloud odometry=outputs/room_run1_vitl/cloud/cloud.ply \\
      --cloud lidar-refined=outputs/room_run1_vitl/cloud_slam/cloud.ply \\
      --out outputs/room_run1_vitl/eval
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from multi_sg.data import DEFAULT_MOUNT, DEFAULT_RUN, Run, transform


def read_ply(path):
    """Binary PLY as written by cloud.build: x y z float32, rgb uint8, frames uint16."""
    with open(path, "rb") as fh:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += fh.readline()
        props = [l.split()[-1].decode() for l in header.splitlines() if l.startswith(b"property")]
        n = int(next(l.split()[-1] for l in header.splitlines() if l.startswith(b"element vertex")))
        types = {"x": "<f4", "y": "<f4", "z": "<f4", "red": "u1", "green": "u1", "blue": "u1",
                 "frames": "<u2"}
        v = np.frombuffer(fh.read(), dtype=[(p, types[p]) for p in props], count=n)
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)


class Grid:
    def __init__(self, lo, hi, res):
        self.lo, self.res = np.asarray(lo), res
        self.W, self.H = (np.ceil((np.asarray(hi) - lo) / res).astype(int) + 1)

    def ij(self, xy):
        ij = np.floor((xy - self.lo) / self.res).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.W) & (ij[:, 1] >= 0) & (ij[:, 1] < self.H)
        return ij, ok

    def counts(self, xy):
        ij, ok = self.ij(xy)
        c = np.zeros((self.H, self.W), np.int32)
        np.add.at(c, (ij[ok, 1], ij[ok, 0]), 1)
        return c

    def dist_to(self, occ, xy):
        """Distance (m) from points xy to the nearest True cell of occ; inf outside the grid."""
        f = cv2.distanceTransform(np.where(occ, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
        ij, ok = self.ij(xy)
        d = np.full(len(xy), np.inf)
        d[ok] = f[ij[ok, 1], ij[ok, 0]] * self.res
        return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(DEFAULT_RUN))
    ap.add_argument("--mount", default=str(DEFAULT_MOUNT))
    ap.add_argument("--poses", required=True, help="refined poses.csv for the reference map")
    ap.add_argument("--cloud", action="append", default=[], metavar="NAME=PLY")
    ap.add_argument("--objects", default=None, help="scene_graph.py output folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.02, help="grid cell, m")
    ap.add_argument("--band", type=float, default=0.05, help="slice half-height around lidar z, m")
    ap.add_argument("--tol", type=float, default=0.05, help="a point within this of a wall is correct, m")
    ap.add_argument("--rmax", type=float, default=8.0)
    ap.add_argument("--min-hits", type=int, default=3,
                    help="reference cell needs this many lidar hits (drops one-off noise)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    run = Run(a.run, a.mount, rmax=a.rmax, poses=a.poses)
    lidar_z = float(run.mount.raw["lidar"]["z"])
    turning = run.turning_mask()
    lidar = np.vstack([transform(run.frame(int(i), load_rgb=False).T_world_robot,
                                 run.frame(int(i), load_rgb=False).scan_robot_now)[:, :2]
                       for i, t in zip(run.idx, turning) if not t])
    clouds = {}
    for spec in a.cloud:
        name, path = spec.split("=", 1)
        xyz = read_ply(path)
        clouds[name] = xyz[np.abs(xyz[:, 2] - lidar_z) < a.band, :2]

    objs = {}
    if a.objects:
        with np.load(Path(a.objects) / "objects_points.npz") as z:
            objs = {k: z[k] for k in z.files}
    allxy = np.vstack([lidar] + list(clouds.values()) + [run.xyyaw[:, :2]])
    lo, hi = np.percentile(allxy, 0.2, 0) - 0.3, np.percentile(allxy, 99.8, 0) + 0.3
    g = Grid(lo, hi, a.res)
    ref = g.counts(lidar) >= a.min_hits
    ref_xy = (np.argwhere(ref)[:, ::-1] + 0.5) * a.res + g.lo

    metrics = dict(reference=dict(source="2D lidar, lidar-refined poses", lidar_z_m=lidar_z,
                                  cells=int(ref.sum()), min_hits=a.min_hits),
                   params=dict(res=a.res, band=a.band, tol=a.tol), clouds={})
    errs = {}
    for name, xy in clouds.items():
        d = g.dist_to(ref, xy)
        d = d[np.isfinite(d)]
        occ = g.counts(xy) > 0
        comp = g.dist_to(occ, ref_xy)
        errs[name] = d
        metrics["clouds"][name] = dict(
            slice_points=int(len(d)),
            median_error_m=float(np.median(d)),
            mean_error_m=float(np.mean(d)),
            within_tol_frac=float(np.mean(d <= a.tol)),
            within_15cm_frac=float(np.mean(d <= 0.15)),
            completeness_frac=float(np.mean(comp <= a.tol)),
        )
    if objs:
        orows = []
        for oid, p in objs.items():
            band = p[np.abs(p[:, 2] - lidar_z) < a.band, :2]
            d = g.dist_to(ref, band) if len(band) else np.array([np.inf])
            orows.append(dict(id=oid, slice_points=len(band),
                              min_dist_m=round(float(d.min()), 3) if len(band) else "",
                              confirmed=int(len(band) > 0 and d.min() <= a.tol)))
        with open(out / "objects_lidar.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(orows[0]))
            w.writeheader()
            w.writerows(orows)
        checkable = [r for r in orows if r["slice_points"] > 0]
        metrics["objects"] = dict(total=len(orows), reach_lidar_plane=len(checkable),
                                  confirmed=sum(r["confirmed"] for r in checkable))
        print(f"objects: {len(orows)} total, {len(checkable)} reach the lidar plane, "
              f"{metrics['objects']['confirmed']} confirmed by lidar (within {100 * a.tol:.0f} cm)")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if not clouds:
        return

    ext = [lo[0], hi[0], lo[1], hi[1]]
    # ---- reference figure
    fig, ax = plt.subplots(figsize=(7, 7 * (hi[1] - lo[1]) / (hi[0] - lo[0]) + 0.6))
    ax.imshow(np.flipud(ref), cmap="Greys", extent=ext, interpolation="nearest", vmin=0, vmax=1)
    ax.plot(run.xyyaw[:, 0], run.xyyaw[:, 1], color="tab:blue", lw=0.8, label="robot path (refined)")
    ax.plot(*run.xyyaw[0, :2], "o", color="tab:green", ms=6, label="start")
    ax.set_title(f"Reference: 2D lidar map at {100 * lidar_z:.0f} cm, lidar-refined poses")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "reference.png", dpi=200)
    plt.close(fig)

    # ---- comparison figure: one map per cloud + cumulative error curves
    n = len(clouds)
    fig, axes = plt.subplots(1, n + 1, figsize=(5.2 * (n + 1), 6.2),
                             gridspec_kw=dict(width_ratios=[1] * n + [0.9]))
    bins = [0, a.tol, 0.15, np.inf]
    cols = ["#1a9850", "#fdae61", "#d73027"]
    labels = [f"<= {100 * a.tol:.0f} cm", f"{100 * a.tol:.0f}-15 cm", "> 15 cm"]
    for ax, (name, xy) in zip(axes, clouds.items()):
        ax.imshow(np.flipud(ref), cmap="Greys", extent=ext, interpolation="nearest",
                  vmin=0, vmax=3, alpha=0.9)
        d = g.dist_to(ref, xy)
        for k in range(3):
            m = (d >= bins[k]) & (d < bins[k + 1])
            ax.scatter(xy[m, 0], xy[m, 1], s=0.3, c=cols[k], label=labels[k], linewidths=0)
        mt = metrics["clouds"][name]
        ax.set_title(f"{name} poses\nmedian error {100 * mt['median_error_m']:.1f} cm, "
                     f"{100 * mt['within_tol_frac']:.0f}% within {100 * a.tol:.0f} cm", fontsize=10)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.legend(loc="lower left", fontsize=7, markerscale=12, title="cloud slice error",
                  title_fontsize=7)
    axes[0].set_ylabel("y (m)")
    ax = axes[-1]
    for (name, d), c in zip(errs.items(), ["tab:orange", "tab:blue", "tab:purple", "tab:gray"]):
        x = np.sort(d)
        ax.plot(100 * x, np.arange(1, len(x) + 1) / len(x), color=c, label=name)
    ax.axvline(100 * a.tol, color="k", ls=":", lw=0.8)
    ax.set_xlim(0, 50); ax.set_ylim(0, 1)
    ax.set_xlabel("distance to nearest lidar wall (cm)")
    ax.set_ylabel("fraction of cloud points (slice)")
    ax.set_title("Cumulative error", fontsize=10)
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(f"Depth cloud vs lidar reference, slice at {100 * lidar_z:.0f} +- "
                 f"{100 * a.band:.0f} cm (grey = reference walls)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=200)
    plt.close(fig)

    for name, mt in metrics["clouds"].items():
        print(f"{name:>14}: median {100 * mt['median_error_m']:.1f} cm, "
              f"{100 * mt['within_tol_frac']:.0f}% within {100 * a.tol:.0f} cm, "
              f"{100 * mt['within_15cm_frac']:.0f}% within 15 cm, "
              f"completeness {100 * mt['completeness_frac']:.0f}%  ({mt['slice_points']} pts)")
    print(f"wrote {out}/reference.png, comparison.png, metrics.json")


if __name__ == "__main__":
    main()
