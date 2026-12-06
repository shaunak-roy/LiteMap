"""Build a click-to-label page for hand-made object ground truth (E0).

A person who knows the room opens the page in a browser, clicks where each real object is on the
lidar map (or drags a box for big ones), names it, and exports data/room_run1_objects_gt.csv.
Clicking anywhere also shows the keyframes whose camera looked at that spot, with a red line at
the image column, so labels can be checked against the photos instead of memory.

The DovSG detections are deliberately NOT drawn: ground truth must not be anchored on them.

Background layers (both in the lidar map frame, x right, y up):
    lidar   cells hit >= --min-hits times by the 2D lidar at 18 cm (black), as in evaluate.py
    cloud   TSDF depth cloud points between 5 cm and 1.5 m (grey), to see tables/shelves
            that sit above the lidar plane

Writes <out>/index.html (map embedded; photos read from the DovSG export by relative path, so
keep <out> next to the export, e.g. outputs/room_run1_gt_tool next to outputs/room_run1_dovsg).

  python3 -m multi_sg.tools.gt_labeler --run work/data/room_run1/room_run1 --poses outputs/room_run1_slam/poses.csv --export outputs/room_run1_dovsg --cloud outputs/room_run1_vitl/cloud_tsdf/cloud.ply --out outputs/room_run1_gt_tool
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

import cv2
import numpy as np

from multi_sg.cloud.evaluate import Grid, read_ply
from multi_sg.data import DEFAULT_MOUNT, Run, transform

TEMPLATE = Path(__file__).with_name("gt_labeler.html")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--mount", default=str(DEFAULT_MOUNT))
    ap.add_argument("--poses", required=True, help="refined poses.csv (lidar map frame)")
    ap.add_argument("--export", required=True, help="DovSG export: rgb/ and poses/ (camera-to-world)")
    ap.add_argument("--cloud", default=None, help="optional depth cloud PLY drawn in grey")
    ap.add_argument("--pred", default=None,
                    help="scene_graph.py output folder: review mode, its objects are shown to be "
                         "marked correct / wrong class / duplicate / not real")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.02, help="map cell, m")
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--rmax", type=float, default=8.0)
    a = ap.parse_args()
    out, export = Path(a.out), Path(a.export)
    out.mkdir(parents=True, exist_ok=True)

    run = Run(a.run, a.mount, rmax=a.rmax, poses=a.poses)
    turning = run.turning_mask()
    lidar = np.vstack([transform(f.T_world_robot, f.scan_robot_now)[:, :2]
                       for f in (run.frame(int(i), load_rgb=False)
                                 for i, t in zip(run.idx, turning) if not t)])
    cloud = None
    if a.cloud:
        xyz = read_ply(a.cloud)
        cloud = xyz[(xyz[:, 2] > 0.05) & (xyz[:, 2] < 1.5), :2]

    allxy = np.vstack([lidar, run.xyyaw[:, :2]])
    lo, hi = np.percentile(allxy, 0.2, 0) - 0.5, np.percentile(allxy, 99.8, 0) + 0.5
    g = Grid(lo, hi, a.res)
    img = np.full((g.H, g.W, 3), 255, np.uint8)
    if cloud is not None:
        c = g.counts(cloud)
        shade = np.clip(235 - 18 * np.log1p(c), 150, 255).astype(np.uint8)
        img[c > 0] = shade[c > 0, None]
    img[g.counts(lidar) >= a.min_hits] = 0
    img = np.flipud(img)                                   # row 0 = top = largest y
    ok, png = cv2.imencode(".png", img[..., ::-1])

    # keyframe cameras (camera-to-world, optical frame: z forward, x right)
    names = sorted(p.stem for p in (export / "poses").glob("*.txt"))
    cams = []
    for n in names:
        T = np.loadtxt(export / "poses" / f"{n}.txt")
        cams.append([round(float(v), 5) for v in T[:3, :4].ravel()])
    rgb_rel = Path(os.path.relpath(export / "rgb", out)).as_posix()
    meta = json.loads((export / "metadata.json").read_text())

    preds = []
    if a.pred:
        import csv
        with open(Path(a.pred) / "objects.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        with np.load(Path(a.pred) / "objects_points.npz") as z:
            for r in rows:
                p = z[r["id"]][:, :2].astype(np.float32)
                hull = cv2.convexHull(p).reshape(-1, 2) if len(p) >= 3 else p
                preds.append(dict(id=r["id"], cls=r["cls"], x=float(r["x"]), y=float(r["y"]),
                                  z=float(r["z"]), det=int(r["detections"]),
                                  on=r["parent"] if r["parent"] and not r["parent"].startswith("floor") else "floor",
                                  hull=[[round(float(u), 3), round(float(v), 3)] for u, v in hull]))
        crops = out / "crops"                                 # perception/export_crops.py
        for q in preds:
            q["crops"] = sorted(f"crops/{p.name}" for p in crops.glob(f"{q['id']}_*.jpg")) if crops.exists() else []
        preds.sort(key=lambda q: (-q["y"], q["x"]))          # top of the map first

    data = dict(
        preds=preds, pred_dir=Path(a.pred).name if a.pred else "",
        res=a.res, lo=[float(lo[0]), float(lo[1])], W=int(g.W), H=int(g.H),
        map_png="data:image/png;base64," + base64.b64encode(png.tobytes()).decode(),
        path=[[round(float(x), 3), round(float(y), 3)] for x, y, _ in run.xyyaw[::5]],
        frames=dict(names=names, T=cams, rgb=rgb_rel, K=meta["K"], w=meta["w"], h=meta["h"]),
        run=Path(a.run).name,
    )
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", json.dumps(data))
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"wrote {out / 'index.html'}  (map {g.W}x{g.H} cells at {a.res} m, {len(names)} keyframes)")


if __name__ == "__main__":
    main()
