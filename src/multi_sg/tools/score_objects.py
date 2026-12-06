"""Score a scene graph's objects against hand-labelled ground truth (E0).

Ground truth: data/<run>_objects_gt.csv from the labeler (multi_sg.tools.gt_labeler), one row per
physical object: cls, x, y (lidar map frame, m), optional box size_x/size_y/yaw_deg, seen. From the
review page it also has a verdict per reviewed prediction; rows marked duplicate or not_real (or
left unreviewed) are not objects and are skipped.
Prediction: objects.csv from perception/scene_graph.py.

Matching (greedy, closest pair first, one-to-one):
    distance   prediction centre to the ground-truth point, or to its box (0 inside the box)
    accepted   distance <= --dist (default 0.5 m)
    class      both classes fall in the same group (CLASS_GROUPS: synonyms such as
               "trash can" ~ "bin"); the class-agnostic score drops this test
Ground-truth objects marked seen=no (the camera never saw them) are left out of recall.

Reported, class-aware and class-agnostic:
    precision  matched predictions / predictions
    recall     matched ground truth / ground truth seen
    position   mean and median distance of matched pairs
    duplicates predictions that would have matched a ground-truth object already taken
               (over-splitting: one real object found as several)

Writes <out>/scores.json, matches.csv, gt_vs_pred.png

  python3 -m multi_sg.tools.score_objects --gt data/room_run1_objects_gt.csv --pred outputs/room_run1_scene_graph --out outputs/room_run1_scene_graph/score
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# synonyms that count as the same class; anything not listed is its own group
CLASS_GROUPS = [
    ["chair", "office chair", "desk chair", "seat"],
    ["stool"],
    ["table", "desk"],
    ["workbench", "work bench", "bench", "work table"],
    ["cabinet", "tool cabinet", "tool chest", "filing cabinet", "drawer", "drawers", "locker"],
    ["bin", "storage bin", "trash can", "trash bin", "garbage can", "waste bin", "wastebasket",
     "recycling bin", "basket"],
    ["box", "cardboard box", "crate", "container", "tote"],
    ["computer", "monitor", "screen", "display", "pc", "desktop computer", "tv", "television"],
    ["laptop"],
    ["cart", "trolley", "utility cart", "tool cart"],
    ["shelf", "shelves", "shelving", "bookshelf", "rack"],
]


def group_of(cls: str) -> str:
    c = cls.strip().lower()
    for g in CLASS_GROUPS:
        if c in g:
            return g[0]
    return c


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def dist_to_gt(px, py, g):
    """Distance from a point to a ground-truth object: its rotated box if it has one, else its point."""
    dx, dy = px - g["x"], py - g["y"]
    if g["sx"] > 0 and g["sy"] > 0:
        c, s = np.cos(np.deg2rad(g["yaw"])), np.sin(np.deg2rad(g["yaw"]))
        lx, ly = c * dx + s * dy, -s * dx + c * dy           # into the box frame
        ex, ey = max(abs(lx) - g["sx"] / 2, 0), max(abs(ly) - g["sy"] / 2, 0)
        return float(np.hypot(ex, ey))
    return float(np.hypot(dx, dy))


def match(gts, preds, max_d, use_class):
    pairs = []
    for i, g in enumerate(gts):
        for j, p in enumerate(preds):
            if use_class and g["group"] != p["group"]:
                continue
            d = dist_to_gt(p["x"], p["y"], g)
            if d <= max_d:
                pairs.append((d, i, j))
    pairs.sort()
    g_used, p_used, m = set(), set(), []
    for d, i, j in pairs:
        if i not in g_used and j not in p_used:
            g_used.add(i)
            p_used.add(j)
            m.append((i, j, d))
    # duplicates: unmatched predictions that are within reach of some (already matched) gt object
    dup = {j for d, i, j in pairs if j not in p_used and i in g_used}
    return m, dup


def summarise(gts, preds, m, dup):
    counted = [i for i, g in enumerate(gts) if g["seen"] != "no"]
    tp_g = {i for i, _, _ in m if gts[i]["seen"] != "no"}
    d = np.array([dd for _, _, dd in m]) if m else np.array([np.nan])
    prec = len(m) / len(preds) if preds else 0.0
    rec = len(tp_g) / len(counted) if counted else 0.0
    return dict(
        predictions=len(preds), ground_truth=len(gts), ground_truth_seen=len(counted),
        matched=len(m), precision=round(prec, 3), recall=round(rec, 3),
        f1=round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
        position_mean_m=round(float(np.nanmean(d)), 3), position_median_m=round(float(np.nanmedian(d)), 3),
        duplicates=len(dup), false_positives_other=len(preds) - len(m) - len(dup),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True, help="scene_graph.py output folder (objects.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dist", type=float, default=0.5, help="match radius, m")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    gts = [dict(id=r["id"], cls=r["cls"], group=group_of(r["cls"]), x=float(r["x"]), y=float(r["y"]),
                sx=float(r.get("size_x") or 0), sy=float(r.get("size_y") or 0),
                yaw=float(r.get("yaw_deg") or 0), seen=(r.get("seen") or "yes").strip().lower())
           for r in read_csv(a.gt)
           # review CSV from the labeler: only real objects are ground truth
           if (r.get("verdict") or "added") in ("correct", "wrong_class", "added")]
    preds = [dict(id=r["id"], cls=r["cls"], group=group_of(r["cls"]), x=float(r["x"]), y=float(r["y"]))
             for r in read_csv(Path(a.pred) / "objects.csv")]

    res = dict(params=dict(dist_m=a.dist, gt=str(a.gt), pred=str(a.pred)))
    rows = []
    for name, use_class in (("class_aware", True), ("class_agnostic", False)):
        m, dup = match(gts, preds, a.dist, use_class)
        res[name] = summarise(gts, preds, m, dup)
        if use_class:
            mg = {i: (j, d) for i, j, d in m}
            mp = {j for _, j, _ in m}
            # per group
            per = {}
            for i, g in enumerate(gts):
                e = per.setdefault(g["group"], dict(gt=0, gt_seen=0, found=0, pred=0))
                e["gt"] += 1
                e["gt_seen"] += g["seen"] != "no"
                e["found"] += i in mg and g["seen"] != "no"
            for p in preds:
                per.setdefault(p["group"], dict(gt=0, gt_seen=0, found=0, pred=0))["pred"] += 1
            res["per_class"] = dict(sorted(per.items(), key=lambda kv: -kv[1]["gt"]))
            for i, g in enumerate(gts):
                j, d = mg.get(i, (None, None))
                rows.append(dict(gt=g["id"], gt_cls=g["cls"], gt_x=g["x"], gt_y=g["y"], seen=g["seen"],
                                 pred=preds[j]["id"] if j is not None else "",
                                 dist_m=round(d, 3) if d is not None else "",
                                 status="match" if j is not None else "missed"))
            for j, p in enumerate(preds):
                if j not in mp:
                    rows.append(dict(gt="", gt_cls="", gt_x="", gt_y="", seen="", pred=p["id"], dist_m="",
                                     status="duplicate" if j in dup else "false positive"))
            matches_ca = m

    with open(out / "matches.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "scores.json").write_text(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 10))
    mp = {j for _, j, _ in matches_ca}
    for i, j, _ in matches_ca:
        ax.plot([gts[i]["x"], preds[j]["x"]], [gts[i]["y"], preds[j]["y"]], color="tab:green", lw=1)
    for g in gts:
        if g["sx"] > 0:
            c, s = np.cos(np.deg2rad(g["yaw"])), np.sin(np.deg2rad(g["yaw"]))
            q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * [g["sx"] / 2, g["sy"] / 2]
            ax.plot(g["x"] + c * q[:, 0] - s * q[:, 1], g["y"] + s * q[:, 0] + c * q[:, 1], color="k", lw=0.8)
        ax.plot(g["x"], g["y"], "s", ms=6, mfc="none" if g["seen"] == "no" else "k", mec="k")
        ax.annotate(g["cls"], (g["x"], g["y"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    px = np.array([[p["x"], p["y"]] for p in preds])
    ok = np.array([j in mp for j in range(len(preds))])
    ax.scatter(px[ok, 0], px[ok, 1], s=14, c="tab:green", label="prediction, matched", zorder=3)
    ax.scatter(px[~ok, 0], px[~ok, 1], s=14, c="tab:red", marker="x", label="prediction, unmatched", zorder=3)
    ax.plot([], [], "ks", label="ground truth")
    ca = res["class_aware"]
    ax.set_title(f"Objects vs ground truth (class-aware, {a.dist} m): precision {ca['precision']:.2f}, "
                 f"recall {ca['recall']:.2f}, {ca['duplicates']} duplicates", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "gt_vs_pred.png", dpi=170)
    plt.close(fig)

    for name in ("class_aware", "class_agnostic"):
        s = res[name]
        print(f"{name:<15} P {s['precision']:.2f}  R {s['recall']:.2f}  F1 {s['f1']:.2f}  "
              f"pos {100 * s['position_mean_m']:.0f} cm mean / {100 * s['position_median_m']:.0f} cm median  "
              f"({s['matched']} matched of {s['predictions']} pred, {s['ground_truth_seen']} gt; "
              f"{s['duplicates']} duplicates)")
    print(f"wrote {out}/scores.json, matches.csv, gt_vs_pred.png")


if __name__ == "__main__":
    main()
