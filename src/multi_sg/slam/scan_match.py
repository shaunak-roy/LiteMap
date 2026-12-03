"""Refine wheel-odometry poses by matching every lidar scan to the map built so far (2D).

Written for MultiSG (no ROB 550 code). A scan-to-map matcher on a distance field:
    map     2 cm grid of wall hits from scans already accepted, in the odom world frame
    field   cv2.distanceTransform of that grid: distance (m) from any cell to the nearest hit
    match   Gauss-Newton on (x, y, yaw) minimising sum Huber(field(T p_i)) over the scan points
            p_i, started from the previous corrected pose + the odometry step since then, with
            a weak prior towards that prediction (odometry = motion model, lidar = correction)
    insert  a matched scan is added to the map once the robot moved >= --ins-dist or turned
            >= --ins-yaw since the last insert, the match was good, and the robot was not
            turning (scans taken while turning are smeared: matched, never mapped)
Every scan is matched against the whole map so far, not only the previous scan, so coming
back to a part of the room already seen pulls the pose onto the existing walls. That bounds
drift in a room-sized run. There is no pose graph / explicit loop closure.

Scans are taken in the robot frame at photo time (data.Frame.scan_robot_now, which uses
odometry over the 0.1-0.25 s photo/scan gap), so the refined pose is the robot pose at the
photo time, the same instant frames.csv's pose refers to.

Writes to --out:
    poses.csv     i, t, x, y, yaw (refined), odom_x, odom_y, odom_yaw, inlier_frac,
                  median_res_m, inserted       -> feed to cloud.build --poses
    compare.png   all scans in the world: odometry poses (left) vs refined (right)
    summary.json  counts, match quality, and "crispness" (occupied 2 cm cells when every
                  scan is drawn: fewer = sharper walls) for odometry vs refined

  python3 -m multi_sg.slam.scan_match --run work/data/room_run1/room_run1 --out outputs/room_run1_slam
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from multi_sg.data import DEFAULT_MOUNT, DEFAULT_RUN, Run, wrap


def rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def to_world(pose, pts):
    return pts @ rot2(pose[2]).T + pose[:2]


def compose(a, d):
    """Pose a followed by step d (d expressed in a's frame)."""
    return np.array([*(a[:2] + rot2(a[2]) @ d[:2]), wrap(a[2] + d[2])])


def between(a, b):
    """Step from pose a to pose b, in a's frame."""
    return np.array([*(rot2(a[2]).T @ (b[:2] - a[:2])), wrap(b[2] - a[2])])


class DistanceMap:
    def __init__(self, lo, hi, res):
        self.lo, self.res = np.asarray(lo, float), res
        self.W, self.H = (np.ceil((np.asarray(hi) - lo) / res).astype(int) + 1)
        self.hits = np.zeros((self.H, self.W), np.uint8)
        self.field = None

    def cells(self, xy):
        ij = np.floor((xy - self.lo) / self.res).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.W) & (ij[:, 1] >= 0) & (ij[:, 1] < self.H)
        return ij[ok]

    def insert(self, xy):
        ij = self.cells(xy)
        self.hits[ij[:, 1], ij[:, 0]] = 1
        free = np.where(self.hits > 0, 0, 255).astype(np.uint8)
        self.field = cv2.distanceTransform(free, cv2.DIST_L2, 5).astype(np.float32) * self.res
        self.gy, self.gx = np.gradient(self.field, self.res)

    def sample(self, xy):
        """Bilinear field value and gradient at world points; NaN outside the grid."""
        f = (xy - self.lo) / self.res - 0.5          # cell centres at integer coordinates
        x0, y0 = np.floor(f[:, 0]).astype(int), np.floor(f[:, 1]).astype(int)
        ok = (x0 >= 0) & (x0 < self.W - 1) & (y0 >= 0) & (y0 < self.H - 1)
        out = np.full((len(xy), 3), np.nan)
        x0, y0, fx, fy = x0[ok], y0[ok], f[ok, 0] - x0[ok], f[ok, 1] - y0[ok]
        for k, g in enumerate((self.field, self.gx, self.gy)):
            out[ok, k] = (g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x0 + 1] * fx * (1 - fy)
                          + g[y0 + 1, x0] * (1 - fx) * fy + g[y0 + 1, x0 + 1] * fx * fy)
        return out


def match(dmap, pts, pred, huber=0.05, outlier=0.3, sig_xy=0.2, sig_yaw=np.deg2rad(10),
          iters=20):
    """Gauss-Newton scan-to-map alignment. Returns pose, inlier fraction, median inlier residual."""
    pose = pred.copy()
    P = np.diag([1 / sig_xy ** 2, 1 / sig_xy ** 2, 1 / sig_yaw ** 2])
    for _ in range(iters):
        R = rot2(pose[2])
        q = pts @ R.T + pose[:2]
        s = dmap.sample(q)
        r, g = s[:, 0], s[:, 1:]
        ok = np.isfinite(r) & (r < outlier)
        if ok.sum() < 20:
            break
        r, g, p = r[ok], g[ok], pts[ok]
        w = np.where(r < huber, 1.0, huber / np.maximum(r, 1e-9))
        dRp = p @ np.array([[-np.sin(pose[2]), -np.cos(pose[2])],
                            [np.cos(pose[2]), -np.sin(pose[2])]]).T
        J = np.column_stack([g[:, 0], g[:, 1], (g * dRp).sum(1)])
        e = pose - pred
        e[2] = wrap(e[2])
        H = (J * w[:, None]).T @ J + P
        b = (J * w[:, None]).T @ r + P @ e
        step = -np.linalg.solve(H, b)
        pose = pose + step
        pose[2] = wrap(pose[2])
        if np.abs(step[:2]).max() < 1e-4 and abs(step[2]) < 1e-4:
            break
    r = dmap.sample(to_world(pose, pts))[:, 0]
    ok = np.isfinite(r) & (r < outlier)
    return pose, ok.mean(), float(np.median(r[ok])) if ok.any() else np.inf


def render(scans, poses, lo, hi, px_per_m, colour_path):
    s = min(px_per_m, 1400 / max(np.asarray(hi) - lo))
    W, H = (np.ceil((np.asarray(hi) - lo) * s).astype(int) + 2)
    img = np.full((H, W, 3), 255, np.uint8)

    def px(xy):
        c = np.clip(np.round((xy[:, 0] - lo[0]) * s).astype(int), 0, W - 1)
        r = np.clip(np.round((hi[1] - xy[:, 1]) * s).astype(int), 0, H - 1)
        return c, r
    for pts, pose in zip(scans, poses):
        c, r = px(to_world(pose, pts))
        img[r, c] = (0, 0, 200)
    c, r = px(np.asarray(poses)[:, :2])
    cv2.polylines(img, [np.stack([c, r], 1).astype(np.int32)], False, colour_path, 1, cv2.LINE_AA)
    cv2.circle(img, (int(c[0]), int(r[0])), 4, (0, 160, 0), -1)
    bar = int(round(s))
    cv2.line(img, (6, H - 10), (6 + bar, H - 10), (0, 0, 0), 2)
    cv2.putText(img, "1 m", (10 + bar, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return img


def crispness(scans, poses, res=0.02):
    """Occupied res-sized cells when all scans are drawn with these poses (fewer = sharper)."""
    xy = np.vstack([to_world(p, s) for s, p in zip(scans, poses)])
    return int(len(np.unique(np.floor(xy / res).astype(np.int64), axis=0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=str(DEFAULT_RUN))
    ap.add_argument("--mount", default=str(DEFAULT_MOUNT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.02, help="map cell size, m")
    ap.add_argument("--rmax", type=float, default=8.0, help="ignore lidar returns beyond this, m")
    ap.add_argument("--ins-dist", type=float, default=0.05, help="insert scan every N m moved")
    ap.add_argument("--ins-yaw", type=float, default=5.0, help="... or every N degrees turned")
    ap.add_argument("--good-res", type=float, default=0.03,
                    help="insert only if the median inlier residual is below this, m")
    ap.add_argument("--good-frac", type=float, default=0.6,
                    help="... and at least this fraction of points are inliers")
    a = ap.parse_args()

    run = Run(a.run, a.mount, rmax=a.rmax)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    turning = run.turning_mask()
    odom = run.xyyaw.copy()

    lo = odom[:, :2].min(0) - a.rmax
    hi = odom[:, :2].max(0) + a.rmax
    dmap = DistanceMap(lo, hi, a.res)

    scans, poses, rows = [], [], []
    last_ins = None
    for k, i in enumerate(run.idx):
        pts = run.frame(int(i), load_rgb=False).scan_robot_now[:, :2]
        scans.append(pts)
        if k == 0:
            pose, frac, res = odom[0].copy(), 1.0, 0.0
        else:
            pred = compose(poses[-1], between(odom[k - 1], odom[k]))
            pose, frac, res = match(dmap, pts, pred)
        ins = False
        if last_ins is None:
            ins = True
        elif not turning[k] and frac >= a.good_frac and res <= a.good_res:
            d = between(last_ins, pose)
            ins = np.hypot(*d[:2]) >= a.ins_dist or abs(d[2]) >= np.deg2rad(a.ins_yaw)
        if ins:
            dmap.insert(to_world(pose, pts))
            last_ins = pose.copy()
        poses.append(pose)
        rows.append(dict(i=int(i), t=f"{run.t[k]:.3f}", x=pose[0], y=pose[1], yaw=pose[2],
                         odom_x=odom[k, 0], odom_y=odom[k, 1], odom_yaw=odom[k, 2],
                         inlier_frac=round(float(frac), 3), median_res_m=round(float(res), 4),
                         inserted=int(ins)))
        if (k + 1) % 250 == 0 or k + 1 == len(run):
            print(f"  {k + 1}/{len(run)}  inlier {frac:.2f}  res {100 * res:.1f} cm  "
                  f"correction {np.hypot(*(pose[:2] - odom[k, :2])):.2f} m "
                  f"{np.rad2deg(wrap(pose[2] - odom[k, 2])):+.1f} deg")

    poses = np.array(poses)
    with open(out / "poses.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    use = ~turning                                       # compare on the unsmeared scans
    sc = [s for s, u in zip(scans, use) if u]
    c_odom, c_ref = crispness(sc, odom[use]), crispness(sc, poses[use])
    both = np.vstack([odom[:, :2], poses[:, :2]])
    vlo, vhi = both.min(0) - 4.0, both.max(0) + 4.0
    left = render(sc, odom[use], vlo, vhi, 100, (220, 90, 0))
    right = render(sc, poses[use], vlo, vhi, 100, (220, 90, 0))
    for img, text in ((left, f"odometry poses  ({c_odom} cells)"),
                      (right, f"lidar-refined poses  ({c_ref} cells)")):
        for col, th in (((255, 255, 255), 3), ((0, 0, 0), 1)):
            cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th, cv2.LINE_AA)
    cv2.imwrite(str(out / "compare.png"),
                np.hstack([left, np.zeros((left.shape[0], 3, 3), np.uint8), right]))

    fr = np.array([r["inlier_frac"] for r in rows[1:]])
    rs = np.array([r["median_res_m"] for r in rows[1:]])
    corr = poses - odom
    summ = dict(
        run=str(run.root), frames=len(run), inserted=int(sum(r["inserted"] for r in rows)),
        params=vars(a) | dict(method="scan-to-map Gauss-Newton on a distance field"),
        inlier_frac_median=float(np.median(fr)), median_res_m_median=float(np.median(rs)),
        bad_matches=int(((fr < a.good_frac) | (rs > a.good_res)).sum()),
        final_correction=dict(xy_m=float(np.hypot(*corr[-1, :2])),
                              yaw_deg=float(np.rad2deg(wrap(corr[-1, 2])))),
        max_correction_xy_m=float(np.hypot(corr[:, 0], corr[:, 1]).max()),
        crispness_cells=dict(odometry=c_odom, refined=c_ref, ratio=c_ref / c_odom),
    )
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(f"inserted {summ['inserted']} scans; median inlier frac {summ['inlier_frac_median']:.2f}, "
          f"median residual {100 * summ['median_res_m_median']:.1f} cm, "
          f"{summ['bad_matches']} weak matches")
    print(f"crispness (2 cm cells, fewer = sharper): odometry {c_odom}, refined {c_ref} "
          f"({100 * c_ref / c_odom:.0f}%)")
    print(f"wrote {out}/poses.csv, compare.png, summary.json")


if __name__ == "__main__":
    main()
