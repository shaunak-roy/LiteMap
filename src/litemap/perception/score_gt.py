"""Score a scene graph against a tape-measured object list (gt_objects.csv).

gt_objects.csv: name, dist_m, x_m, y_m, note. dist_m = tape distance from the robot centre at
the start (odometry origin = the scene graph's world origin) to the object's NEAREST surface.
Most objects have only dist_m, so the geometric check is a range check:

    range(object) = min over the object's 3D points of hypot(x, y)     (horizontal, metres)
    error         = range(object) - dist_m

Matching (DovSG's own grounding, not label words: CLIP text-vs-text similarity between
different words is ~0.6-0.7 for everything, so it cannot tell a synonym from a wrong label):
  - GT with known x_m, y_m (the AprilTag wall): the object whose nearest point is closest to
    (x_m, y_m), within --pos-gate.
  - otherwise: the GT name is a CLIP text query against every object's fused CLIP image
    feature (as query_objects.py). Candidates = the query's top --top objects whose
    |range error| <= --gate. GT objects are assigned one-to-one, highest similarity first.
  - duplicates: further unassigned objects in the same top --top list within the gate are
    the same real object split in two (over-segmentation), counted separately.
  - --verify CSV (name, object, correct, note): a person's check of the match against the
    detection crops (written to crops.jpg); 'no' overrules an automatic match.

Recall = found / GT objects (also without the tiny tape_measure and pencil).
Precision = objects that are a GT object (assigned + duplicates) / all objects; and the
unassigned rest split into 'on lidar walls' (>= 50% of their points in the 18 +- 5 cm slice
within 5 cm of a lidar return: maze panels and posts, real but not in the GT list) and other.

AprilTag wall: x also measured in the cloud (--cloud, nearest surface straight ahead) and in
the first lidar scan (--run).

Run in .venv-dovsg, by file path:
  .venv-dovsg/bin/python src/litemap/perception/score_gt.py --sg outputs/small_run1_scene_graph --gt data/small_run1/gt_objects.csv --cloud outputs/small_run1_vitl/cloud_tsdf_max1m/cloud.ply --poses outputs/small_run1_slam/poses.csv --run data/small_run1 --out outputs/small_run1_scene_graph/gt
"""
import argparse
import csv
import json
import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from litemap.paths import DOVSG_ROOT  # noqa: E402
sys.path.insert(0, str(DOVSG_ROOT))       # instance_objects.pkl holds DovSG classes

TINY = ("tape_measure", "pencil")


def read_ply_xyz(path):
    import open3d as o3d
    return np.asarray(o3d.io.read_point_cloud(str(path)).points)


def crop_sheet(path, rows, inst, export):
    """One row per (GT name, object): label + up to 4 largest detection crops."""
    tiles_all = []
    for label, oid in rows:
        o = inst[oid]
        boxes = sorted(zip(o["image_name"], o["xyxy"]), key=lambda b: -(b[1][2] - b[1][0]) * (b[1][3] - b[1][1]))[:4]
        tiles = []
        for name, b in boxes:
            im = cv2.imread(str(export / "rgb" / f"{name}.jpg"))
            x0, y0, x1, y1 = [int(v) for v in b]
            c = im[max(0, y0 - 15):y1 + 15, max(0, x0 - 15):x1 + 15]
            tiles.append(cv2.resize(c, (150, 150)))
        while len(tiles) < 4:
            tiles.append(np.full((150, 150, 3), 255, np.uint8))
        lab = np.full((150, 300, 3), 255, np.uint8)
        for n, s in enumerate(label):
            cv2.putText(lab, s, (6, 32 + 28 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1, cv2.LINE_AA)
        tiles_all.append(np.hstack([lab] + tiles))
    if tiles_all:
        cv2.imwrite(str(path), np.vstack(tiles_all), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sg", required=True, help="scene_graph.py --out folder")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--export", default=None, help="DovSG export folder (for crops.jpg)")
    ap.add_argument("--cloud", default=None, help="cloud .ply for the AprilTag-wall check")
    ap.add_argument("--poses", default=None, help="poses.csv: lidar walls for the precision split")
    ap.add_argument("--run", default=None, help="run folder: lidar scans (walls, AprilTag check)")
    ap.add_argument("--verify", default=None, help="CSV name,object,correct,note from a check of crops.jpg")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=3, help="query top-k considered")
    ap.add_argument("--gate", type=float, default=0.30, help="max |range error| for a match, m")
    ap.add_argument("--pos-gate", type=float, default=0.15, help="max distance to a known x/y, m")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sg, out = Path(a.sg).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    gt_path = Path(a.gt).resolve()
    cloud_path = Path(a.cloud).resolve() if a.cloud else None
    poses_path = Path(a.poses).resolve() if a.poses else None
    run_path = Path(a.run).resolve() if a.run else None
    verify_path = Path(a.verify).resolve() if a.verify else None
    export = Path(a.export).resolve() if a.export else None

    with open(gt_path) as fh:
        gt = list(csv.DictReader(fh))
    with open(sg / "objects.csv") as fh:
        objs = list(csv.DictReader(fh))
    pts = np.load(sg / "objects_points.npz")
    with open(sg / "memory" / "instance_objects.pkl", "rb") as f:
        inst = {o["class_id"]: o for o in pickle.load(f)}
    ids = [o["id"] for o in objs]
    cls = {o["id"]: o["cls"] for o in objs}
    rng = {i: float(np.min(np.hypot(pts[i][:, 0], pts[i][:, 1]))) for i in ids}
    near = {i: pts[i][np.argmin(np.hypot(pts[i][:, 0], pts[i][:, 1])), :2] for i in ids}

    cwd = os.getcwd()
    os.chdir(DOVSG_ROOT)                     # DovSG's checkpoint paths are relative to its root
    from dovsg.perception.models.myclip import MyClip
    clip = MyClip(device=a.device)
    os.chdir(cwd)
    names = [g["name"].replace("_", " ") for g in gt]
    with torch.no_grad():
        tq = clip.get_text_feature(names).float().cpu().numpy()
    tq /= np.linalg.norm(tq, axis=1, keepdims=True)
    F = np.stack([np.asarray(inst[i]["clip_ft"], np.float32).reshape(-1) for i in ids])
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    Q = tq @ F.T                                             # GT x object

    # ---- matching
    match, how = {}, {}
    used = set()
    for k, g in enumerate(gt):                               # known positions first
        if g["x_m"] and g["y_m"]:
            p = np.array([float(g["x_m"]), float(g["y_m"])])
            j = min(ids, key=lambda i: np.min(np.hypot(*(pts[i][:, :2] - p).T)))
            if np.min(np.hypot(*(pts[j][:, :2] - p).T)) <= a.pos_gate:
                match[k], how[k] = j, "position"
                used.add(j)
    pairs = []
    for k, g in enumerate(gt):
        if k in match:
            continue
        d = float(g["dist_m"])
        for j in np.argsort(-Q[k])[:a.top]:
            if abs(rng[ids[j]] - d) <= a.gate:
                pairs.append((-Q[k, j], k, ids[j]))
    for _, k, oid in sorted(pairs):
        if k in match or oid in used:
            continue
        match[k], how[k] = oid, "query"
        used.add(oid)
    dups = {}
    for k, g in enumerate(gt):
        if k not in match or how[k] != "query":
            continue
        d = float(g["dist_m"])
        dups[k] = [ids[j] for j in np.argsort(-Q[k])[:a.top]
                   if ids[j] not in used and abs(rng[ids[j]] - d) <= a.gate]

    verified = {}
    if verify_path and verify_path.exists():
        with open(verify_path) as fh:
            for r in csv.DictReader(fh):
                verified[(r["name"], r["object"])] = (r["correct"].strip().lower() == "yes", r.get("note", ""))

    rows = []
    for k, g in enumerate(gt):
        d = float(g["dist_m"])
        jq = int(np.argmax(Q[k]))
        r = dict(name=g["name"], dist_m=d, match_by=how.get(k, ""), object="", object_class="",
                 range_m="", error_cm="", auto_found=False, verified="", found=False,
                 duplicates="", nearest_x="", nearest_y="", detections="",
                 query_top1=ids[jq], query_top1_class=cls[ids[jq]], query_sim=round(float(Q[k, jq]), 3))
        oid = match.get(k)
        if oid is not None:
            v = verified.get((g["name"], oid))
            r.update(object=oid, object_class=cls[oid], range_m=round(rng[oid], 3),
                     error_cm=round((rng[oid] - d) * 100, 1), auto_found=True,
                     verified="" if v is None else ("yes" if v[0] else "no"),
                     found=True if v is None else v[0],
                     duplicates=";".join(x for x in dups.get(k, [])
                                         if verified.get((g["name"], x), (True,))[0]),
                     nearest_x=round(float(near[oid][0]), 3), nearest_y=round(float(near[oid][1]), 3),
                     detections=int(inst[oid]["num_detections"]))
        rows.append(r)

    found = [r for r in rows if r["found"]]
    big = [r for r in rows if r["name"] not in TINY]
    gt_objs = {r["object"] for r in found} | {d for r in found for d in [x for x in r["duplicates"].split(";") if x]}
    errs = np.array([abs(r["error_cm"]) for r in found if r["match_by"] == "query"] +
                    [abs(r["error_cm"]) for r in found if r["match_by"] == "position"])

    # ---- unassigned objects: on the lidar walls (maze panels / posts) or not
    on_wall = {}
    if run_path and poses_path:
        from litemap.data import Run, transform
        run = Run(run_path, poses=poses_path)
        tm = run.turning_mask()
        lid = np.vstack([transform((f := run.frame(int(i), load_rgb=False)).T_world_robot, f.scan_robot_now)[:, :2]
                         for n, i in enumerate(run.idx) if n % 5 == 0 and not tm[n]])
        cell = np.unique(np.floor(lid / 0.05).astype(np.int64), axis=0)
        cellset = {tuple(c) for c in cell}
        nb = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        for i in ids:
            if i in gt_objs:
                continue
            p = pts[i]
            s = p[(p[:, 2] > 0.13) & (p[:, 2] < 0.23), :2]
            if len(s) < 5:
                on_wall[i] = False
                continue
            c = np.floor(s / 0.05).astype(np.int64)
            hit = np.array([any((cx + dx, cy + dy) in cellset for dx, dy in nb) for cx, cy in c])
            on_wall[i] = bool(hit.mean() >= 0.5)
    rest = [i for i in ids if i not in gt_objs]
    n_wall = sum(on_wall.get(i, False) for i in rest)

    # ---- AprilTag wall
    tag = {}
    gt_tag = next((g for g in gt if g["x_m"]), None)
    if gt_tag and cloud_path:
        xyz = read_ply_xyz(cloud_path)
        sel = (np.abs(xyz[:, 1]) < 0.05) & (xyz[:, 2] > 0.02) & (xyz[:, 2] < 0.30) & (xyz[:, 0] > 0.05) & (xyz[:, 0] < 1.5)
        if sel.sum():
            xs = np.sort(xyz[sel, 0])
            tag["cloud_x_m"] = round(float(np.median(xs[xs < xs[0] + 0.05])), 3)
    if gt_tag and run_path:
        from litemap.data import Run, transform
        r0 = Run(run_path)
        f = r0.frame(int(r0.idx[0]), load_rgb=False)
        p = transform(f.T_world_robot, f.scan_robot_now)
        ahead = p[(np.abs(p[:, 1]) < 0.05) & (p[:, 0] > 0)]
        if len(ahead):
            tag["lidar_x_m"] = round(float(np.median(ahead[:, 0])), 3)
    if gt_tag:
        tag["gt_x_m"], tag["gt_y_m"] = float(gt_tag["x_m"]), float(gt_tag["y_m"])
        r_tag = next(r for r in rows if r["name"] == gt_tag["name"])
        tag["scene_graph_object"] = r_tag["object"]
        tag["scene_graph_nearest_xy"] = [r_tag["nearest_x"], r_tag["nearest_y"]]

    summ = dict(
        scene_graph=str(sg), objects=len(objs), gt_objects=len(gt),
        recall=len(found) / len(gt), recall_without_tiny=sum(r["found"] for r in big) / len(big),
        found=[r["name"] for r in found], missed=[r["name"] for r in rows if not r["found"]],
        auto_matched=sum(r["auto_found"] for r in rows),
        rejected_by_check=[r["name"] for r in rows if r["verified"] == "no"],
        gt_object_detections=len(gt_objs), duplicates=len(gt_objs) - len(found),
        precision=len(gt_objs) / len(objs), precision_unique=len(found) / len(objs),
        unassigned_on_lidar_walls=n_wall, unassigned_other=len(rest) - n_wall,
        mean_abs_error_cm=float(errs.mean()) if len(errs) else None,
        median_abs_error_cm=float(np.median(errs)) if len(errs) else None,
        apriltag_wall=tag,
        settings=dict(top=a.top, gate_m=a.gate, pos_gate_m=a.pos_gate,
                      range="min hypot(x, y) over the object's points", verify=str(verify_path or "")),
    )
    with open(out / "gt_scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "gt_summary.json").write_text(json.dumps(summ, indent=2))

    if export:
        sheet = []
        for r in rows:
            for oid in ([r["object"]] if r["object"] else []) + [x for x in r["duplicates"].split(";") if x]:
                sheet.append(((r["name"], f"{oid}  ({cls[oid]})", f"tape {r['dist_m']:.2f}  range {rng[oid]:.2f} m",
                               f"{inst[oid]['num_detections']} det  {'match' if oid == r['object'] else 'duplicate'}"), oid))
        crop_sheet(out / "crops.jpg", sheet, inst, export)

    print(f"{'GT object':<24}{'tape':>6}  {'by':<9}{'object':<26}{'range':>7}{'err cm':>8}  {'found':<6}duplicates")
    for r in rows:
        rg = f"{r['range_m']:.2f}" if r["range_m"] != "" else "-"
        er = f"{r['error_cm']:+.0f}" if r["error_cm"] != "" else "-"
        fd = "yes" if r["found"] else ("no*" if r["verified"] == "no" else "no")
        print(f"{r['name']:<24}{r['dist_m']:>6.2f}  {r['match_by'] or '-':<9}{r['object'] or '-':<26}{rg:>7}{er:>8}  "
              f"{fd:<6}{r['duplicates']}")
    print(json.dumps({k: v for k, v in summ.items() if k not in ("settings",)}, indent=2))
    print(f"wrote {out}/gt_scores.csv, gt_summary.json" + (", crops.jpg" if export else ""))


if __name__ == "__main__":
    main()
