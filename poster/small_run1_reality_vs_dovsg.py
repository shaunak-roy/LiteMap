"""small_run1: what is really there (lidar + tape) vs what DovSG built, side by side.

Reality, independent of DovSG and of the depth network:
  - walls and free-standing objects = the 2D lidar map (18 cm high) drawn with the corrected
    poses; cells hit by >= 3 scans
  - each ground-truth object's real position = the free-standing lidar blob (a connected group
    of cells that is not part of the maze walls, < 0.8 m across) whose nearest point is within
    --tol of the tape distance. Objects lower than the lidar (soda can, tape measure, pencil)
    have no blob: only their tape circle is known. The AprilTag wall uses its taped (x, y).
DovSG: the scene graph's objects (matches from perception/score_gt.py, checked by eye).
Position error = distance between the centre of the lidar blob and the centre of the DovSG
object's points at 5-30 cm height (both seen from above).

Writes outputs/small_run1_reality_vs_dovsg.png and .csv

  python3 poster/small_run1_reality_vs_dovsg.py --variant nocut
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from litemap.data import Run, transform  # noqa: E402

OUT = ROOT / "outputs"
VAR = {"nocut": ("small_run1_scene_graph_nocut", "cloud_tsdf", "3 m depth range"),
       "max1m": ("small_run1_scene_graph", "cloud_tsdf_max1m", "1.0 m depth cut")}
RES = 0.02
# lower than the lidar plane (18.35 cm), from the objects' sizes: never given a lidar position
LOW = {"soda_can": "~12 cm", "tape_measure": "~6 cm", "pencil": "~1 cm"}


def lidar_map(run_dir, poses):
    run = Run(run_dir, poses=poses)
    tm = run.turning_mask()
    pts = np.vstack([transform((f := run.frame(int(i), load_rgb=False)).T_world_robot, f.scan_robot_now)[:, :2]
                     for n, i in enumerate(run.idx) if n % 2 == 0 and not tm[n]])
    lo = pts.min(0) - 0.2
    ij = np.floor((pts - lo) / RES).astype(int)
    H, W = ij[:, 1].max() + 1, ij[:, 0].max() + 1
    hits = np.zeros((H, W), np.int32)
    np.add.at(hits, (ij[:, 1], ij[:, 0]), 1)
    occ = (hits >= 3).astype(np.uint8)
    return occ, lo


def blobs(occ, lo, max_size=0.8):
    """Free-standing lidar blobs: connected components (after closing 2-cell gaps) < max_size."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    out = []
    for c in range(1, n):
        w, h = stats[c, 2] * RES, stats[c, 3] * RES
        if max(w, h) > max_size or stats[c, 4] < 6:
            continue
        yy, xx = np.nonzero((lab == c) & (occ > 0))
        if len(xx) == 0:
            continue
        xy = np.stack([xx, yy], 1) * RES + lo + RES / 2
        out.append(dict(xy=xy, centre=xy.mean(0), range=float(np.min(np.hypot(*xy.T))), size=(w, h)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(VAR), default="nocut")
    ap.add_argument("--tol", type=float, default=0.15,
                    help="blob range vs tape distance, m. 0.15 (not 0.12) because the suitcase's blob is "
                         "1.30 m vs tape 1.42 m; DovSG's own 'luggage' detections (frames 97-99, 152-153) "
                         "land on that blob, which confirms it. All other blobs match within 8 cm.")
    a = ap.parse_args()
    sg_name, cloud_name, label = VAR[a.variant]
    sg = OUT / sg_name
    with open(ROOT / "data/small_run1/gt_objects.csv") as fh:
        gt = list(csv.DictReader(fh))
    with open(sg / "gt" / "gt_scores.csv") as fh:
        sc = {r["name"]: r for r in csv.DictReader(fh)}
    with open(sg / "objects.csv") as fh:
        objs = list(csv.DictReader(fh))
    pts = np.load(sg / "objects_points.npz")

    occ, lo = lidar_map(ROOT / "data/small_run1", OUT / "small_run1_slam/poses.csv")
    bl = blobs(occ, lo)
    oy, ox = np.nonzero(occ)
    wall_xy = np.stack([ox, oy], 1) * RES + lo + RES / 2

    # blobs to GT objects: all pairs within --tol, best |range - tape| first, one-to-one
    pairs = sorted((abs(b["range"] - float(g["dist_m"])), gi, k) for gi, g in enumerate(gt)
                   for k, b in enumerate(bl) if not g["x_m"] and g["name"] not in LOW
                   and abs(b["range"] - float(g["dist_m"])) <= a.tol)
    blob_of, used = {}, set()
    for _, gi, k in pairs:
        if gi not in blob_of and k not in used:
            blob_of[gi] = k
            used.add(k)
    rows = []
    for gi, g in enumerate(gt):
        d = float(g["dist_m"])
        real, how = None, "below lidar height: tape circle only"
        if g["x_m"]:
            real, how = np.array([float(g["x_m"]), float(g["y_m"])]), "taped (x, y)"
        elif g["name"] in LOW:
            how = f"{LOW[g['name']]} tall, below the lidar: tape circle only"
        elif gi in blob_of:
            k = blob_of[gi]
            real, how = bl[k]["centre"], f"lidar blob, nearest {bl[k]['range']:.2f} m"
        s = sc[g["name"]]
        found = s["found"] == "True"
        dv = None
        if found:
            p = pts[s["object"]]
            p = p[(p[:, 2] > 0.05) & (p[:, 2] < 0.30)] if ((p[:, 2] > 0.05) & (p[:, 2] < 0.30)).sum() > 10 else p
            dv = p[:, :2].mean(0)
        err = float(np.hypot(*(dv - real))) if (dv is not None and real is not None) else None
        rows.append(dict(name=g["name"], tape_m=d, reality=how,
                         real_x=None if real is None else round(float(real[0]), 2),
                         real_y=None if real is None else round(float(real[1]), 2),
                         dovsg_object=s["object"] if found else "", dovsg_label=s["object_class"] if found else "",
                         dovsg_x=None if dv is None else round(float(dv[0]), 2),
                         dovsg_y=None if dv is None else round(float(dv[1]), 2),
                         dovsg_range_err_cm=s["error_cm"] if found else "",
                         position_err_cm=None if err is None else round(err * 100, 1)))

    with open(OUT / f"small_run1_reality_vs_dovsg_{a.variant}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---------------- figure
    pcd = o3d.io.read_point_cloud(str(OUT / "small_run1_vitl" / cloud_name / "cloud.ply"))
    xyz, rgb = np.asarray(pcd.points), np.asarray(pcd.colors)
    keep = (xyz[:, 2] > 0.03) & (xyz[:, 2] < 0.6)
    cmap = plt.get_cmap("tab10")
    col = {g["name"]: cmap(n % 10) for n, g in enumerate(gt)}
    fig, axs = plt.subplots(1, 2, figsize=(20, 10.5), sharex=True, sharey=True)
    th = np.linspace(0, 2 * np.pi, 300)

    ax = axs[0]
    ax.scatter(wall_xy[:, 0], wall_xy[:, 1], s=0.6, c="#9a9a9a", linewidths=0)
    for b in bl:
        ax.scatter(b["xy"][:, 0], b["xy"][:, 1], s=1.5, c="#555", linewidths=0)
    for r in rows:
        c = col[r["name"]]
        if r["real_x"] is None:
            ax.plot(r["tape_m"] * np.cos(th), r["tape_m"] * np.sin(th), ":", color=c, lw=0.8)
            a_ = np.deg2rad({"soda_can": 185, "tape_measure": 150, "pencil": 205}.get(r["name"], 180))
            ax.annotate(f"{r['name'].replace('_', ' ')} (low, tape {r['tape_m']:.2f} m)",
                        (r["tape_m"] * np.cos(a_), r["tape_m"] * np.sin(a_)), fontsize=7.5, color=c, ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=c, alpha=0.85))
        else:
            ax.plot(r["real_x"], r["real_y"], "o", ms=12, mfc="none", mec=c, mew=2.2)
            ax.annotate(f"{r['name'].replace('_', ' ')}\ntape {r['tape_m']:.2f} m", (r["real_x"], r["real_y"]),
                        xytext=(9, 7), textcoords="offset points", fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=c, alpha=0.9))
    ax.set_title("WHAT IS THERE: lidar map (grey walls, dark = free-standing objects)\n"
                 "objects placed from the lidar and checked against the tape (dotted = too low for the lidar)",
                 fontsize=10.5)

    ax = axs[1]
    ax.scatter(xyz[keep, 0], xyz[keep, 1], s=0.4, c=rgb[keep], linewidths=0, alpha=0.6)
    matched = {r["dovsg_object"] for r in rows if r["dovsg_object"]}
    for o in objs:
        if o["id"] in matched:
            continue
        p = pts[o["id"]]
        ax.scatter(p[:, 0], p[:, 1], s=0.5, c="#a8bfdc", linewidths=0)
    for r in rows:
        c = col[r["name"]]
        if r["dovsg_object"]:
            p = pts[r["dovsg_object"]]
            ax.scatter(p[:, 0], p[:, 1], s=2.5, color=c, linewidths=0)
            ax.annotate(f"\"{r['dovsg_label']}\"" + (f"\n{r['position_err_cm']:.0f} cm from real" if r["position_err_cm"] is not None
                                                    else f"\nrange err {float(r['dovsg_range_err_cm']):+.0f} cm"),
                        (r["dovsg_x"], r["dovsg_y"]), xytext=(9, 7), textcoords="offset points", fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=c, alpha=0.9))
            if r["real_x"] is not None:
                ax.plot(r["real_x"], r["real_y"], "o", ms=12, mfc="none", mec=c, mew=1.2, alpha=0.7)
        elif r["real_x"] is not None:
            ax.plot(r["real_x"], r["real_y"], "x", ms=12, color="#c0392b", mew=2.5)
            ax.annotate(f"{r['name'].replace('_', ' ')}: MISSED", (r["real_x"], r["real_y"]), xytext=(9, -14),
                        textcoords="offset points", fontsize=8, color="#c0392b", weight="bold")
    n_found = sum(1 for r in rows if r["dovsg_object"])
    pe = [r["position_err_cm"] for r in rows if r["position_err_cm"] is not None]
    ax.set_title(f"WHAT DovSG BUILT ({label}): point cloud + {len(objs)} objects (light blue = not in the list)\n"
                 f"{n_found} of {len(rows)} listed objects found (DovSG's label in quotes); "
                 f"position vs lidar: mean {np.mean(pe):.0f} cm over {len(pe)} objects; red x = missed",
                 fontsize=10.5)
    for ax in axs:
        ax.plot(0, 0, "o", color="#2a9d3a", ms=9)
        ax.annotate("", xy=(0.25, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2))
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        ax.set_xlabel("x (m)")
        ax.set_xlim(-3.9, 1.0)
        ax.set_ylim(-2.6, 3.4)
    axs[0].set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(OUT / f"small_run1_reality_vs_dovsg_{a.variant}.png", dpi=150)
    for r in rows:
        print(f"{r['name']:<22} tape {r['tape_m']:.2f}  {r['reality']:<38} DovSG {r['dovsg_label'] or 'MISSED':<11} "
              f"pos err {r['position_err_cm'] if r['position_err_cm'] is not None else '-'} cm")
    print(f"wrote outputs/small_run1_reality_vs_dovsg_{a.variant}.png, .csv")


if __name__ == "__main__":
    main()
