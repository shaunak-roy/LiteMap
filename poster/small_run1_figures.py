"""Poster figures for small_run1 and the room_run1 vs small_run1 comparison table.

Every number is read from a result file in outputs/, none is typed. Writes outputs/small_run1_*:
    small_run1_overlay.jpg       lidar dots on a photo (alignment check)
    small_run1_poses.png         lidar map with odometry vs corrected poses (scan_match compare.png)
    small_run1_path.png          odometry vs corrected path + loop-closure drift
    small_run1_calib_fit.png     per-frame calibration fits (10 frames)
    small_run1_depth.png         photo | raw network | calibrated depth
    small_run1_cloud_eval.png    clouds vs lidar walls (evaluate comparison.png)
    small_run1_cloud_tsdf.png    TSDF cloud, 1.0 m cut, from above;  ..._nocut.png  without the cut
    small_run1_objects.png       DovSG objects on the cloud, from above
    small_run1_scene_graph.png   DovSG scene graph
    small_run1_det_*.jpg         DovSG detections on frames showing ground-truth objects
    small_run1_gt_photo.jpg      the setup photos with the ground-truth objects labelled,
                                 green = DovSG found it, red = missed
    small_run1_gt_topdown.png    ground truth vs DovSG on the cloud from above: tape distance as
                                 a circle around the start, the matched object and its nearest point
    small_run1_comparison.csv / .md / .png   room_run1 vs small_run1 (no cut / 1.0 m cut)

  python3 poster/small_run1_figures.py
"""
import csv
import json
import shutil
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
RUN = ROOT / "data/small_run1"
VITL = OUT / "small_run1_vitl"
# scene graph variants: (scene graph folder, cloud it was built on, label)
VARIANTS = {
    "nocut": (OUT / "small_run1_scene_graph_nocut", "cloud_tsdf", "TSDF cloud, 3 m depth range (no extra cut)"),
    "max1m": (OUT / "small_run1_scene_graph", "cloud_tsdf_max1m", "TSDF cloud, 1.0 m depth cut"),
}

# hand-placed label points on the setup photos (pixels of the saved files)
PHOTO_LABELS = {
    "setup_2.jpg": {"basketball": (240, 362), "bucket": (652, 230), "soda_can": (724, 422),
                    "hand_sanitizer_bottle": (1020, 385), "suitcase": (1372, 420),
                    "paper_towel_roll": (398, 620), "tape_measure": (856, 254), "pencil": (1475, 372)},
    "setup_1.jpg": {"helmet": (2528, 1190), "pencil": (1785, 1245), "suitcase": (2105, 1377),
                    "hand_sanitizer_bottle": (1033, 1659)},
}
GREEN, RED = (40, 160, 60), (40, 40, 210)          # BGR


def j(p):
    return json.loads(Path(p).read_text())


def copy_figures():
    src = {
        "small_run1_overlay.jpg": OUT / "small_run1_overlays/overlay_001774.jpg",
        "small_run1_poses.png": OUT / "small_run1_slam/compare.png",
        "small_run1_path.png": OUT / "small_run1_slam/path.png",
        "small_run1_calib_fit.png": VITL / "calib/fit_grid.png",
        "small_run1_depth.png": VITL / "calib/depth_grid.png",
        "small_run1_cloud_eval.png": VITL / "eval/comparison.png",
        "small_run1_cloud_tsdf_max1m.png": VITL / "cloud_tsdf_max1m/topdown.png",
        "small_run1_cloud_tsdf_nocut.png": VITL / "cloud_tsdf/topdown.png",
    }
    for v, (sg, _, _) in VARIANTS.items():
        src[f"small_run1_objects_{v}.png"] = sg / "objects_topdown.png"
        src[f"small_run1_scene_graph_{v}.png"] = sg / "scene_graph.png"
        src[f"small_run1_gt_crops_{v}.jpg"] = sg / "gt" / "crops.jpg"
    for name, p in src.items():
        if p.exists():
            shutil.copy(p, OUT / name)
        else:
            print(f"missing {p}")


def gt_rows(sg):
    with open(sg / "gt" / "gt_scores.csv") as fh:
        return {r["name"]: r for r in csv.DictReader(fh)}


def label_photos(rows, variant, label):
    panels = []
    for fname, labels in PHOTO_LABELS.items():
        im = cv2.imread(str(OUT / "small_run1_setup" / fname))
        s = 1600 / im.shape[1]
        im = cv2.resize(im, (1600, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        for name, (u, v) in labels.items():
            r = rows.get(name, {})
            found = r.get("found") == "True"
            col = GREEN if found else RED
            u, v = int(u * s), int(v * s)
            err = f"{float(r['error_cm']):+.0f} cm" if r.get("error_cm") else ""
            txt = f"{name.replace('_', ' ')}  {float(r.get('dist_m', 0)):.2f} m"
            txt2 = (f"DovSG: {r['object']}  ({err})" if found else "DovSG: missed")
            cv2.circle(im, (u, v), 9, col, 3, cv2.LINE_AA)
            fs, th = 0.55, 1
            (w1, h1), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            (w2, _), _ = cv2.getTextSize(txt2, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            x0 = min(max(4, u - max(w1, w2) // 2), im.shape[1] - max(w1, w2) - 8)
            y0 = v - 22 - 2 * (h1 + 8)
            if y0 < 4:
                y0 = v + 18
            cv2.rectangle(im, (x0 - 4, y0), (x0 + max(w1, w2) + 4, y0 + 2 * (h1 + 8) + 4), (255, 255, 255), -1)
            cv2.rectangle(im, (x0 - 4, y0), (x0 + max(w1, w2) + 4, y0 + 2 * (h1 + 8) + 4), col, 2)
            cv2.putText(im, txt, (x0, y0 + h1 + 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), th, cv2.LINE_AA)
            cv2.putText(im, txt2, (x0, y0 + 2 * h1 + 13), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
        panels.append(im)
    h = min(p.shape[0] for p in panels)
    img = np.hstack([p[:h] for p in panels])
    bar = np.full((44, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, f"small_run1 ground truth (tape distance from start). DovSG on {label}: "
                "green = found (DovSG object, range error), red = missed",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.imwrite(str(OUT / f"small_run1_gt_photo_{variant}.jpg"), np.vstack([bar, img]), [cv2.IMWRITE_JPEG_QUALITY, 92])


def gt_topdown(rows, v, sg, cut, label):
    pcd = o3d.io.read_point_cloud(str(VITL / cut / "cloud.ply"))
    xyz, rgb = np.asarray(pcd.points), np.asarray(pcd.colors)
    keep = (xyz[:, 2] > 0.03) & (xyz[:, 2] < 0.8)
    run = Run(RUN, poses=OUT / "small_run1_slam/poses.csv")
    turning = run.turning_mask()
    lid = [transform(run.frame(int(i), load_rgb=False).T_world_robot,
                     run.frame(int(i), load_rgb=False).scan_robot_now)[:, :2]
           for k, i in enumerate(run.idx) if k % 10 == 0 and not turning[k]]
    lid = np.vstack(lid)
    pts = np.load(sg / "objects_points.npz")
    with open(sg / "objects.csv") as fh:
        objs = list(csv.DictReader(fh))
    summ = j(sg / "gt" / "gt_summary.json")

    fig, ax = plt.subplots(figsize=(10, 11))
    ax.scatter(lid[:, 0], lid[:, 1], s=0.3, c="#b0b0b0", linewidths=0, label="lidar walls")
    ax.scatter(xyz[keep, 0], xyz[keep, 1], s=0.5, c=rgb[keep], linewidths=0)
    matched = {r["object"] for r in rows.values() if r["found"] == "True"}
    for o in objs:                                   # other objects, faint
        if o["id"] in matched:
            continue
        p = pts[o["id"]]
        ax.scatter(p[:, 0], p[:, 1], s=0.6, c="#9db7d5", linewidths=0)
    cmap = plt.get_cmap("tab10")
    th = np.linspace(0, 2 * np.pi, 400)
    for n, (name, r) in enumerate(rows.items()):
        d = float(r["dist_m"])
        col = cmap(n % 10)
        found = r["found"] == "True"
        ax.plot(d * np.cos(th), d * np.sin(th), ls="--" if found else ":", lw=0.8, color=col, alpha=0.7)
        if found:
            p = pts[r["object"]]
            ax.scatter(p[:, 0], p[:, 1], s=2, color=col, linewidths=0)
            nx_, ny_ = float(r["nearest_x"]), float(r["nearest_y"])
            ax.plot([0, nx_], [0, ny_], color=col, lw=1)
            ax.plot(nx_, ny_, "*", color=col, ms=11, mec="k", mew=0.5)
            ax.annotate(f"{name.replace('_', ' ')}\ntape {d:.2f} m, err {float(r['error_cm']):+.0f} cm",
                        (nx_, ny_), xytext=(6, 6), textcoords="offset points", fontsize=7.5,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.9))
        else:
            a = np.deg2rad(200 + 18 * n)
            ax.annotate(f"{name.replace('_', ' ')} {d:.2f} m: missed", (d * np.cos(a), d * np.sin(a)),
                        fontsize=7, color=col, ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.8))
    tag = summ.get("apriltag_wall", {})
    ax.plot(tag.get("gt_x_m", 0.35), tag.get("gt_y_m", 0), "s", mfc="none", mec="k", ms=10)
    ax.annotate(f"AprilTag wall: tape x = {tag.get('gt_x_m', 0.35):.2f} m, cloud {tag.get('cloud_x_m', float('nan')):.2f} m, "
                f"lidar {tag.get('lidar_x_m', float('nan')):.2f} m", (tag.get("gt_x_m", 0.35), 0),
                xytext=(10, -22), textcoords="offset points", fontsize=7.5)
    ax.annotate("", xy=(0.25, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2, color="k"))
    ax.plot(0, 0, "o", color="#2a9d3a", ms=9)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], ls="", marker="s", color="#b0b0b0", label="lidar walls"),
                       Line2D([], [], ls="", marker="s", color="#9db7d5", label="other DovSG objects"),
                       Line2D([], [], ls="", marker="*", color="k", ms=10, label="matched object, nearest point"),
                       Line2D([], [], ls="--", color="k", label="tape distance (dotted = missed)")],
              loc="lower right", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(alpha=0.25)
    rec = summ["recall"] * 100
    ax.set_title(f"small_run1: ground truth vs DovSG ({label}), from above\n"
                 f"circle = tape distance from the start (green dot); star = matched object's nearest point.  "
                 f"recall {rec:.0f}%, without tape measure/pencil {summ['recall_without_tiny'] * 100:.0f}%, "
                 f"mean |error| {summ['mean_abs_error_cm']:.0f} cm", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"small_run1_gt_topdown_{v}.png", dpi=170)
    plt.close(fig)


def pick_detection_frames(rows, sg, v, n=3):
    """Exported DovSG frames whose detections include the most ground-truth objects."""
    import pickle
    sm = sg / "memory" / "semantic_memory"
    vis = sg / "memory" / "visualization"
    if not sm.exists() or not vis.exists():
        return []
    want = {rows[k]["object_class"] for k in rows if rows[k]["found"] == "True"}
    score = []
    for p in sorted(sm.glob("*.pkl")):
        try:
            d = pickle.load(open(p, "rb"))
        except Exception:
            continue
        names = d.get("classes", []) if isinstance(d, dict) else []
        ids = d.get("class_id", []) if isinstance(d, dict) else []
        dets = {names[int(c)] for c in ids if int(c) < len(names)} if len(names) else set()
        score.append((len(dets & want), p.stem))
    score.sort(reverse=True)
    out = []
    for k, (_, stem) in enumerate(score[:n]):
        src = vis / f"{stem}.jpg"
        if src.exists():
            shutil.copy(src, OUT / f"small_run1_det_{v}_{'abc'[k]}.jpg")
            out.append(stem)
    return out


def comparison_table():
    rs, ss = j(OUT / "room_run1_slam/drift.json"), j(OUT / "small_run1_slam/drift.json")
    rc = j(OUT / "room_run1_vitl/calib/summary.json")["summary"]["logpwl_fw"]
    sc = j(OUT / "small_run1_vitl/calib/summary.json")["summary"]["logpwl_fw"]
    re_ = j(OUT / "room_run1_vitl/eval/metrics.json")["clouds"]["lidar-refined+TSDF"]
    se = j(VITL / "eval/metrics.json")["clouds"]
    s0, s1 = se["lidar-refined+TSDF"], se["TSDF max-depth 1.0 m"]
    rt, st0, st1 = (j(OUT / "room_run1_vitl/cloud_tsdf/summary.json"), j(VITL / "cloud_tsdf/summary.json"),
                    j(VITL / "cloud_tsdf_max1m/summary.json"))
    with open(OUT / "room_run1_scene_graph/objects.csv") as fh:
        ro = list(csv.DictReader(fh))
    so, g = {}, {}
    for v, (sg, _, _) in VARIANTS.items():
        with open(sg / "objects.csv") as fh:
            so[v] = list(csv.DictReader(fh))
        g[v] = j(sg / "gt" / "gt_summary.json")
    dash = "–"
    pct = lambda x: f"{x * 100:.0f}%"
    cm = lambda x: f"{x * 100:.1f} cm"
    dr = lambda d: f"{d['xy_m'] * 100:.0f} cm / {abs(d['yaw_deg']):.1f}°"
    rows = [
        ("Frames (5 Hz)", rs["frames"], ss["frames"], ss["frames"]),
        ("Path length", f"{rs['path_length_m']:.1f} m", f"{ss['path_length_m']:.1f} m", f"{ss['path_length_m']:.1f} m"),
        ("End–start drift, odometry", dr(rs["drift_odometry"]), dr(ss["drift_odometry"]), dash),
        ("End–start drift, lidar-corrected", dr(rs["drift_corrected"]), dr(ss["drift_corrected"]), dash),
        ("Corrected end vs direct first/last scan ICP", cm(rs["corrected_vs_icp_m"]), cm(ss["corrected_vs_icp_m"]), dash),
        ("Depth error after calibration (held-out lidar)", f"{rc['lidar']['median']:.1f}%", f"{sc['lidar']['median']:.1f}%", dash),
        ("  … lidar < 1.5 m / floor", f"{rc['near']['median']:.1f}% / {rc['floor']['median']:.1f}%",
         f"{sc['near']['median']:.1f}% / {sc['floor']['median']:.1f}%", dash),
        ("Depth cut (calibrated Z)", f"{rt['params']['zmax']:.0f} m", f"{st0['params']['zmax']:.0f} m", "1.0 m"),
        ("TSDF keyframes", rt["keyframes"], st0["keyframes"], st1["keyframes"]),
        ("Cloud vs lidar walls: median error", cm(re_["median_error_m"]), cm(s0["median_error_m"]), cm(s1["median_error_m"])),
        ("  mean error", cm(re_["mean_error_m"]), cm(s0["mean_error_m"]), cm(s1["mean_error_m"])),
        ("  within 5 cm", pct(re_["within_tol_frac"]), pct(s0["within_tol_frac"]), pct(s1["within_tol_frac"])),
        ("  within 15 cm", pct(re_["within_15cm_frac"]), pct(s0["within_15cm_frac"]), pct(s1["within_15cm_frac"])),
        ("  wall coverage", pct(re_["completeness_frac"]), pct(s0["completeness_frac"]), pct(s1["completeness_frac"])),
        ("Points kept (TSDF cloud)", f"{rt['points']:,}", f"{st0['points']:,}", f"{st1['points']:,}"),
        ("  pixels kept per keyframe", pct(rt["pixels_kept_frac"]), pct(st0["pixels_kept_frac"]), pct(st1["pixels_kept_frac"])),
        ("Scene graph built on", "3 m cloud", "3 m cloud", "1.0 m cloud"),
        ("Scene-graph objects / classes", f"{len(ro)} / {len({o['cls'] for o in ro})}",
         *[f"{len(so[v])} / {len({o['cls'] for o in so[v]})}" for v in ("nocut", "max1m")]),
        ("GT recall: all 10 / without tape measure, pencil", "no GT",
         *[f"{pct(g[v]['recall'])} / {pct(g[v]['recall_without_tiny'])}" for v in ("nocut", "max1m")]),
        ("  missed", "–", *[", ".join(x.replace("_", " ") for x in g[v]["missed"]) for v in ("nocut", "max1m")]),
        ("GT range error, found objects (mean / median abs. error)", "no GT",
         *[f"{g[v]['mean_abs_error_cm']:.1f} / {g[v]['median_abs_error_cm']:.1f} cm" for v in ("nocut", "max1m")]),
        ("AprilTag wall x (tape 0.35 m)", "–",
         *[f"{g[v]['apriltag_wall']['scene_graph_nearest_xy'][0]:.2f} m ({g[v]['apriltag_wall']['scene_graph_object']})"
           for v in ("nocut", "max1m")]),
        ("Objects that are a GT object (incl. split copies)", "no GT",
         *[f"{g[v]['gt_object_detections']} of {g[v]['objects']} ({pct(g[v]['precision'])}); {g[v]['duplicates']} split copies"
           for v in ("nocut", "max1m")]),
        ("  rest: on lidar walls (maze panels, posts) / other", "–",
         *[f"{g[v]['unassigned_on_lidar_walls']} / {g[v]['unassigned_other']}" for v in ("nocut", "max1m")]),
    ]
    head = ["Metric", "room_run1 (3 m cut)", "small_run1, no cut (3 m)", "small_run1, 1.0 m cut"]
    with open(OUT / "small_run1_comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (OUT / "small_run1_comparison.md").write_text("\n".join(md) + "\n")
    fig, ax = plt.subplots(figsize=(13, 0.36 * len(rows) + 1))
    ax.axis("off")
    t = ax.table(cellText=[[str(c) for c in r] for r in rows], colLabels=head, loc="center", cellLoc="left",
                 colWidths=[0.40, 0.2, 0.2, 0.2])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.35)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#ccc")
        if r == 0:
            cell.set_facecolor("#00274c")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif r % 2 == 0:
            cell.set_facecolor("#f4f6f8")
    ax.set_title("room_run1 vs small_run1: same pipeline and settings", fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "small_run1_comparison.png", dpi=170)
    plt.close(fig)
    print("\n".join(md))


def main():
    copy_figures()
    for v, (sg, cut, label) in VARIANTS.items():
        rows = gt_rows(sg)
        label_photos(rows, v, label)
        gt_topdown(rows, v, sg, cut, label)
        print(f"{v}: detection frames {pick_detection_frames(rows, sg, v)}")
    comparison_table()
    print("wrote outputs/small_run1_* figures and small_run1_comparison.{csv,md,png}")


if __name__ == "__main__":
    main()
