"""Final ROB 535 poster (E0 on two environments), 48 x 36 in landscape, four areas:
    1 DovSG and what we add   2 Method   3 Results (geometry cards, E0 tiles, maze figure)   4 References

Every number is read from a result file in outputs/ or data/, never typed. Figures are prepared
into poster/final/figures/. Writes poster/final/poster_final.{html,pdf} and preview.png with
headless Chrome (build_poster.py still builds the Dec 5 version).

  python3 poster/build_poster_final.py
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "poster"))
from e0_with_photos import maps_part  # noqa: E402

OUT = ROOT / "outputs"
P = ROOT / "poster" / "final"
FIG = P / "figures"
W, H = 5568, 3648          # layout size in CSS px (designed at 55 x 36 in)
PAGE_IN = (55, 36)          # printed size, inches; the layout is scaled uniformly to fit
SCALE = PAGE_IN[1] * 96 / H  # 0.947: height-limited so it never spills onto a 2nd page
PW, PH = round(W * SCALE), PAGE_IN[1] * 96
AUTHORS = "Siddhartha Kundu &middot; Arnav Yadavilli &middot; Shaunak Roy &middot; Jihao Zheng"


def j(p):
    return json.loads(Path(p).read_text())


def rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def trim_panels(src, dst, margin=12):
    """scan_match compare.png: two panels split by a black line; crop each panel to its content."""
    import numpy as np
    im = cv2.imread(str(src))
    dark = (im < 40).all(2).mean(0) > 0.9                  # the black separator column(s)
    cut = int(np.flatnonzero(dark).mean())
    panels = []
    for p in (im[:, :cut - 3], im[:, cut + 4:]):
        ink = ~(p > 235).all(2) & ~((p[..., 0] > 150) & (p[..., 2] < 120))   # red scan ink, not the blue path
        ink[:40] = False                                    # ignore the title text and the scale bar
        ink[-40:] = False
        ys, xs = np.nonzero(ink)
        q = lambda v, lo, hi: (int(np.percentile(v, lo)), int(np.percentile(v, hi)))  # noqa: E731
        (ya, yb), (xa, xb) = q(ys, 0.2, 99.8), q(xs, 0.2, 99.8)   # ignore a few stray far points
        panels.append((ya, yb, xa, xb))
    y0 = max(0, min(b[0] for b in panels) - margin)
    y1 = max(b[1] for b in panels) + margin
    out = []
    for (a, b, c, d), p in zip(panels, (im[:, :cut - 3], im[:, cut + 4:])):
        out.append(p[y0:y1, max(0, c - margin):d + margin])
    h = min(o.shape[0] for o in out)
    for o, tag in zip(out, ("a", "b")):                     # odometry (a), corrected (b)
        cv2.imwrite(str(dst).replace(".png", f"_{tag}.png"), o[:h])


def render_pose_pair(run_dir, poses_csv, dst):
    """Lidar scans drawn with wheel-odometry poses (left) and corrected poses (right), with the
    canvas covering every scan point (scan_match.compare.png uses a 4 m margin around the path,
    so far walls get pinned to its border)."""
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from litemap.data import Run
    from litemap.slam.scan_match import render, to_world
    run = Run(run_dir, rmax=8.0)
    pr = rows(poses_csv)
    odo = np.array([[float(r["odom_x"]), float(r["odom_y"]), float(r["odom_yaw"])] for r in pr])
    cor = np.array([[float(r["x"]), float(r["y"]), float(r["yaw"])] for r in pr])
    tm = run.turning_mask()
    keep = [k for k in range(len(pr)) if not tm[k]]
    scans = [run.frame(int(run.idx[k]), load_rgb=False).scan_robot_now[:, :2] for k in keep]
    allw = np.vstack([to_world(p, sc) for P in (odo, cor) for p, sc in zip(P[keep], scans)])
    lo, hi = allw.min(0) - 0.2, allw.max(0) + 0.2
    left = render(scans, odo[keep], lo, hi, 200, (220, 90, 0))
    right = render(scans, cor[keep], lo, hi, 200, (220, 90, 0))
    cv2.imwrite(str(dst), np.hstack([left, np.zeros((left.shape[0], 4, 3), np.uint8), right]))


def strip_titles(img):
    """Drop the panel titles above gt_figure's map frames (the poster's legend line says it)."""
    import numpy as np
    frame = (np.abs(img.astype(int) - 153).max(2) < 25).mean(1) > 0.25   # the #999 frame line
    top = int(np.flatnonzero(frame)[0])
    return img[max(0, top - 3):]


def crop_frames(img):
    """Crop gt_figure's two framed map panels to the frames themselves (no outer margin)."""
    import numpy as np
    m = np.abs(img.astype(int) - 153).max(2) < 25                       # the #999 frame lines
    r = np.flatnonzero(m.mean(1) > 0.25)
    c = np.flatnonzero(m.mean(0) > 0.5)
    return img[r.min():r.max() + 1, c.min():c.max() + 1]


def split_frames(img, dst):
    """Split gt_figure's two framed panels into two images (each keeps its own frame)."""
    import numpy as np
    m = np.abs(img.astype(int) - 153).max(2) < 25
    cols = np.flatnonzero(m.mean(0) > 0.5)                   # vertical frame lines
    edges = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)   # 4 edges: L1, R1, L2, R2
    assert len(edges) == 4, f"expected 4 frame edges, found {len(edges)}"
    mid = (edges[1].max() + edges[2].min()) // 2             # between panel 1's right and panel 2's left
    a, b = img[:, :mid], img[:, mid:]
    for part, tag in ((a, "a"), (b, "b")):
        pm = np.abs(part.astype(int) - 153).max(2) < 25
        c = np.flatnonzero(pm.mean(0) > 0.5)
        cv2.imwrite(str(dst).replace(".png", f"_{tag}.png"), part[:, c.min():c.max() + 1])


def depth_example(dst, frame=1005, n=3):
    """What Depth Anything V2 does on one maze frame: its depth map (top) and the photo (bottom), with
    three lidar points marked. Labels: network depth on the map; true (lidar) and our corrected depth
    on the photo. Uses calibrate.py's own anchors and per-frame model."""
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from litemap.data import Run
    from litemap.depth.calibrate import fit_full, lidar_anchors, load_depth
    run = Run(ROOT / "data/small_run1")
    cam = run.mount.raw["camera"]
    f = run.frame(frame)
    photo = f.rgb[..., ::-1].copy()
    f.rgb = np.zeros_like(f.rgb)
    d = load_depth(OUT / f"small_run1_vitl/depth_mm/{frame:06d}.png")
    u, v, z, zn = lidar_anchors(f, d)
    _, fn = fit_full(f, d, cam["z"], np.deg2rad(cam["pitch_deg"]))
    zc = fn(zn)
    # skip points on object edges, where the lidar beam and the pixel see different surfaces
    good = np.abs(zc - z) / z < 0.10
    u, v, z, zn, zc = u[good], v[good], z[good], zn[good], zc[good]
    # three points: near, middle, far, spread across the image
    order = np.argsort(z)
    pick = []
    for q in (0.02, 0.97, 0.5)[:n]:                      # near, far, then middle; >= 180 px apart in u
        target = int(q * (len(order) - 1))
        for k in sorted(range(len(order)), key=lambda r: abs(r - target)):
            idx = order[k]
            if all(abs(u[idx] - u[j]) >= 180 for j in pick) and 60 < u[idx] < 580:
                pick.append(idx)
                break
    t = np.clip(255 * (1 - np.nan_to_num(d, nan=6.0) / 6.0), 0, 255).astype(np.uint8)
    dmap = cv2.applyColorMap(t, cv2.COLORMAP_TURBO)

    def tag(img, x, y, lines, col):
        cv2.circle(img, (x, y), 9, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 9, col, 3, cv2.LINE_AA)
        fs, th = 0.82, 2
        sizes = [cv2.getTextSize(s_, cv2.FONT_HERSHEY_DUPLEX, fs, th)[0] for s_ in lines]
        w = max(s_[0] for s_ in sizes) + 14
        hh = sum(s_[1] + 10 for s_ in sizes) + 6
        x0 = int(min(max(4, x - w // 2), img.shape[1] - w - 4))
        y0 = y - hh - 16 if y - hh - 16 > 4 else y + 16
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + hh), (255, 255, 255), -1)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + hh), col, 2)
        yy = y0 + 4
        for s_, sz in zip(lines, sizes):
            yy += sz[1] + 8
            cv2.putText(img, s_, (x0 + 7, yy), cv2.FONT_HERSHEY_DUPLEX, fs, (20, 20, 20), 2, cv2.LINE_AA)
    # the photo as an inset (top right), so the figure is one image tall; labels drawn on top of it
    iw, ih = 272, 204
    inset = cv2.resize(photo, (iw, ih), interpolation=cv2.INTER_AREA)
    y0, x0 = 8, 640 - iw - 8
    dmap[y0 - 3:y0 + ih + 3, x0 - 3:x0 + iw + 3] = 255
    dmap[y0:y0 + ih, x0:x0 + iw] = inset
    for k in pick:
        x, y = int(round(u[k])), int(round(v[k]))
        tag(dmap, x, y, [f"network {zn[k]:.1f} m", f"true {z[k]:.2f} m", f"ours {zc[k]:.2f} m"], (40, 40, 200))
    for col, th in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(dmap, "Depth Anything V2 output", (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, col, th, cv2.LINE_AA)
        cv2.putText(dmap, "photo", (x0 + 6, y0 + 22), cv2.FONT_HERSHEY_DUPLEX, 0.6, col, th, cv2.LINE_AA)
    cv2.imwrite(str(dst), dmap)


def depth_figure(dst, row=2):
    """Photo on top, raw network depth | our corrected depth below, labelled (maze frame 1027)."""
    import numpy as np
    g = cv2.imread(str(OUT / "small_run1_vitl/calib/depth_grid.png"))   # rows of photo|raw|calibrated
    r = g[480 * row:480 * (row + 1)]
    photo, raw, cal = r[:, :640], r[:, 640:1280], r[:, 1280:1920]
    for im in (photo, raw, cal):                            # hide the grid's own small labels
        im[:40] = cv2.resize(im[40:41], (640, 40))
    half = [cv2.resize(x, (318, 238), interpolation=cv2.INTER_AREA) for x in (raw, cal)]
    white = np.full((238, 4, 3), 255, np.uint8)
    bottom = np.hstack([half[0], white, half[1]])
    out = np.vstack([photo, np.full((4, 640, 3), 255, np.uint8), bottom])

    def label(img, txt, x, y):
        for col, th in (((0, 0, 0), 6), ((255, 255, 255), 2)):
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.9, col, th, cv2.LINE_AA)
    label(out, "photo", 12, 34)
    label(out, "raw depth", 10, 484 + 32)
    label(out, "our depth", 332, 484 + 32)
    cv2.imwrite(str(dst), out)


def prepare_figures():
    FIG.mkdir(parents=True, exist_ok=True)
    for old in FIG.glob("*"):
        old.unlink()
    shutil.copy(ROOT / "poster/figures/um_logo.png", FIG / "um_logo.png")
    shutil.copy(ROOT / "poster/figures/photo.jpg", FIG / "room_view.jpg")
    shutil.copy(OUT / "small_run1_setup/setup_overview.png", FIG / "maze_photo.png")
    shutil.copy(OUT / "small_run1_det_nocut_a.jpg", FIG / "dovsg_frame.jpg")
    shutil.copy(OUT / "small_run1_setup/mbot_1.png", FIG / "mbot.png")
    shutil.copy(OUT / "small_run1_setup/mbot_2.png", FIG / "mbot_2.png")
    shutil.copy(OUT / "room_run1_setup/room_photo.png", FIG / "room_photo.png")
    shutil.copy(ROOT / "poster/figures/qr_github.png", FIG / "qr.png")
    shutil.copytree(ROOT / "poster/fonts", P / "fonts", dirs_exist_ok=True)   # static fonts: editable in Acrobat
    depth_example(FIG / "depth_example.png")
    for name, run_dir, out in (("room_run1", ROOT / "work/data/room_run1/room_run1", "poses_room.png"),
                               ("small_run1", ROOT / "data/small_run1", "poses_maze.png")):
        render_pose_pair(run_dir, OUT / f"{name}_slam/poses.csv", FIG / "_full.png")
        trim_panels(FIG / "_full.png", FIG / out)
    (FIG / "_full.png").unlink()
    split_frames(crop_frames(strip_titles(maps_part(ROOT / "docs/figures/E0_gt_vs_dovsg_on_cloud_poster_highlights.png", 15))), FIG / "e0_room.png")
    split_frames(crop_frames(strip_titles(maps_part(OUT / "small_run1_e0/figures/E0_gt_vs_dovsg_on_cloud_poster_highlights.png"))), FIG / "e0_maze.png")


def e0_counts(gt_csv):
    r = rows(gt_csv)
    nv = {k: sum(x.get("verdict") == k for x in r) for k in ("correct", "wrong_class", "not_real", "duplicate")}
    n = sum(nv.values())
    bins = [x for x in r if x.get("pred_cls", "").lower() in ("bin", "trash can", "storage bin")]
    return dict(n=n, real=100 * (nv["correct"] + nv["wrong_class"]) / n, right=100 * nv["correct"] / n,
                bins_ok=sum(x["verdict"] == "correct" for x in bins), bins=len(bins))


MBOT_H = 520                 # MBot photo height (CSS px), shown whole
F4 = 3.75                    # results column width, in units of one left column


def row_heights(col_w=None, gap=24, budget=1510):
    """One height per row so its four images (two red panels, two point-cloud panels) fill the
    results column with three equal gaps; both rows scaled down together if they would not fit
    the column's vertical budget (CSS px at zoom 1.27)."""
    if col_w is None:                                       # CSS px at zoom 1.27, minus padding and gaps
        col_w = (W / 1.27 - 80 - 3 * 40) * F4 / (3 + F4) - 10

    def asp(name):
        im = cv2.imread(str(FIG / name))
        return im.shape[1] / im.shape[0]
    rowsum = {r: sum(asp(f"{k}_{t}.png") for k in (f"poses_{r}", f"e0_{r}") for t in "ab")
              for r in ("room", "maze")}
    h_lab = (col_w - 3 * gap) / rowsum["room"]
    h_maze = (col_w - 3 * gap) / rowsum["maze"]
    k = min(1.0, budget / (h_lab + h_maze))
    return dict(h_lab=f"{h_lab * k:.0f}", h_maze=f"{h_maze * k:.0f}", gap=gap, f4=F4)


def main():
    prepare_figures()
    dr = {k: j(OUT / f"{k}_slam/drift.json") for k in ("room_run1", "small_run1")}
    cal = {k: j(OUT / f"{k}_vitl/calib/summary.json")["summary"] for k in ("room_run1", "small_run1")}
    ev_r = j(OUT / "room_run1_vitl/eval/metrics.json")["clouds"]
    ev_s = j(OUT / "small_run1_vitl/eval/metrics.json")["clouds"]
    e_r, e_s = e0_counts(ROOT / "data/room_run1_objects_gt.csv"), e0_counts(ROOT / "data/small_run1_objects_gt.csv")
    gsum = j(OUT / "small_run1_scene_graph_nocut/gt/gt_summary.json")
    rv = rows(OUT / "small_run1_reality_vs_dovsg_nocut.csv")
    pe = [float(r["position_err_cm"]) for r in rv if r["position_err_cm"]]

    d = dict(
        W=W, H=H, scale=f"{SCALE:.5f}", authors=AUTHORS,
        dr_r_o=f"{dr['room_run1']['drift_odometry']['xy_m'] * 100:.0f}",
        dr_r_c=f"{dr['room_run1']['drift_corrected']['xy_m'] * 100:.0f}",
        dr_s_o=f"{dr['small_run1']['drift_odometry']['xy_m'] * 100:.0f}",
        dr_s_c=f"{dr['small_run1']['drift_corrected']['xy_m'] * 100:.0f}",
        raw_r=f"{cal['room_run1']['raw']['lidar']['median']:.0f}", cal_r=f"{cal['room_run1']['logpwl_fw']['lidar']['median']:.0f}",
        raw_s=f"{cal['small_run1']['raw']['lidar']['median']:.0f}", cal_s=f"{cal['small_run1']['logpwl_fw']['lidar']['median']:.1f}",
        map_r=f"{ev_r['lidar-refined+TSDF']['within_tol_frac'] * 100:.0f}",
        map_s=f"{ev_s['TSDF max-depth 1.0 m']['within_tol_frac'] * 100:.0f}",
        er_real=f"{e_r['real']:.0f}", es_real=f"{e_s['real']:.0f}", er_right=f"{e_r['right']:.0f}",
        es_right=f"{e_s['right']:.0f}", er_bins=f"{e_r['bins_ok']}/{e_r['bins']}", es_bins=f"{e_s['bins_ok']}/{e_s['bins']}",
        **row_heights(), mbot_h=MBOT_H,
        n_found=len(gsum["found"]), n_gt=gsum["gt_objects"], pe_mean=f"{sum(pe) / len(pe):.0f}",
    )
    P.mkdir(parents=True, exist_ok=True)
    page = P / "poster_final.html"
    page.write_text(TEMPLATE.format(**d))
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        print(f"wrote {page}; no Chrome: print it to PDF at 55 x 36 in")
        return
    common = [chrome, "--headless", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=15000"]
    subprocess.run(common + ["--no-pdf-header-footer", f"--print-to-pdf={P / 'poster_final.pdf'}", page.as_uri()],
                   check=True, capture_output=True)
    # same poster as a tagged PDF: Acrobat Pro's "Edit PDF" keeps text editable and images as movable objects
    subprocess.run(common + ["--no-pdf-header-footer", "--export-tagged-pdf",
                             f"--print-to-pdf={P / 'poster_final_acrobat.pdf'}", page.as_uri()],
                   check=True, capture_output=True)
    subprocess.run(common + [f"--window-size={PW},{PH}", f"--screenshot={P / 'preview.png'}", page.as_uri()],
                   check=True, capture_output=True)
    # one folder to share: print PDF + editable Acrobat PDF + the fonts Acrobat needs to edit text
    share = P / "share_LiteMap_poster"
    (share / "fonts").mkdir(parents=True, exist_ok=True)
    shutil.copy(P / "poster_final.pdf", share / "LiteMap_poster_PRINT_55x36.pdf")
    shutil.copy(P / "poster_final_acrobat.pdf", share / "LiteMap_poster_EDITABLE_Acrobat_55x36.pdf")
    for f in (ROOT / "poster/fonts").glob("*.ttf"):
        shutil.copy(f, share / "fonts" / f.name)
    (share / "README.txt").write_text(
        "LiteMap - ROB 535 poster, 55 x 36 in\n\n"
        "LiteMap_poster_PRINT_55x36.pdf      send this one to the printer\n"
        "LiteMap_poster_EDITABLE_Acrobat_55x36.pdf   open in Adobe Acrobat Pro -> Tools -> Edit PDF;\n"
        "    text is live (retype, move, resize) and every picture is a separate object.\n\n"
        "Before editing text, install the four fonts in fonts/ (Source Sans 3, free, SIL Open Font License)\n"
        "so Acrobat can type in the same font. After editing, File -> Save As a new PDF for printing.\n\n"
        "previous_version_v1/  first version (legend line under the cards, no limitations).\n"
        "previous_version_v2/  lab room first, two limitations.\n")
    print(f"wrote {P / 'poster_final.pdf'}, {P / 'poster_final_acrobat.pdf'} (55 x 36 in), {P / 'preview.png'}"
          f" and the share folder {share}")


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>LiteMap - ROB 535 final poster</title>
<style>
@font-face {{ font-family:"Source Sans 3"; font-weight:400; src:url("fonts/SourceSans3-Regular.ttf"); }}
@font-face {{ font-family:"Source Sans 3"; font-weight:600; src:url("fonts/SourceSans3-Semibold.ttf"); }}
@font-face {{ font-family:"Source Sans 3"; font-weight:700; src:url("fonts/SourceSans3-Bold.ttf"); }}
@font-face {{ font-family:"Source Sans 3"; font-weight:800; src:url("fonts/SourceSans3-Black.ttf"); }}
</style>
<style>
@page {{ size: 55in 36in; margin: 0; }}
html {{ zoom:{scale}; }}
:root {{ --blue:#00274C; --maize:#FFCB05; --ink:#1b1f24; --mute:#55606b; --rule:#d5dbe1; --pale:#f3f5f8;
         --green:#1a9850; --orange:#f28e2b; --red:#d62728; }}
* {{ box-sizing:border-box; }}
html, body {{ margin:0; width:{W}px; height:{H}px; }}
body {{ font-family:"Source Sans 3","DejaVu Sans",sans-serif; color:var(--ink); font-size:38px; line-height:1.3;
       background:#fff; display:flex; flex-direction:column; }}
header {{ background:var(--blue); color:#fff; display:grid; grid-template-columns:auto 1fr auto auto; gap:60px; align-items:center;
          padding:36px 80px 40px; border-bottom:22px solid var(--maize); }}
.logo {{ height:280px; width:auto; border:0; border-radius:0; padding-right:60px; border-right:6px solid var(--maize); }}
.title {{ text-align:center; }}
.title h1 {{ margin:0; font-size:110px; line-height:1.02; font-weight:800; }}
.title .sub {{ font-size:50px; color:var(--maize); margin-top:16px; font-weight:600; }}
.title .auth {{ font-size:42px; margin-top:14px; }}
.course {{ text-align:right; font-size:42px; line-height:1.3; border-left:6px solid var(--maize); padding-left:50px; }}
.course b {{ color:var(--maize); font-size:50px; }}
.qr {{ display:flex; flex-direction:column; align-items:center; gap:6px; }}
.qr img {{ height:230px; width:230px; border:0; border-radius:8px; background:#fff; padding:10px; }}
.qr span {{ font-size:28px; color:var(--maize); font-weight:700; }}
main {{ zoom:1.27; flex:1; display:grid; grid-template-columns:0.82fr 0.9fr 1.3fr {f4}fr; gap:0 40px; padding:30px 40px 24px; min-height:0; }}
.col {{ display:flex; flex-direction:column; gap:30px; min-width:0; }}
.half {{ flex:1 1 0; min-height:0; display:flex; flex-direction:column; }}
.spread {{ justify-content:space-between; }}
.bigtext p {{ font-size:42px; line-height:1.3; }}
.bigtext .add {{ font-size:40px; line-height:1.3; }}
.bigtext .cap {{ font-size:35px; }}
.mbotrow {{ display:grid; grid-template-columns:1.45fr 1fr; gap:20px; align-items:center; }}
.mbotrow ul {{ font-size:34px; padding-left:34px; }}
.half .grow {{ flex:1 1 0; min-height:0; width:100%; object-fit:contain; border:0; border-radius:0; }}
.area {{ font-size:30px; font-weight:800; color:#fff; background:var(--blue); display:inline-block; border-radius:40px;
         padding:4px 26px; margin-bottom:12px; letter-spacing:.04em; align-self:flex-start; }}
h2 {{ font-size:64px; color:var(--blue); margin:0 0 18px; padding-bottom:10px; border-bottom:8px solid var(--maize); line-height:1.05; }}
h3 {{ font-size:44px; color:var(--blue); margin:6px 0 10px; }}
p {{ margin:0 0 16px; }}
ul {{ margin:0; padding-left:44px; }} li {{ margin-bottom:14px; }}
img {{ width:100%; display:block; border:2px solid var(--rule); border-radius:10px; }}
.cap {{ font-size:33px; color:var(--mute); margin:8px 0 0; line-height:1.25; }}
.add {{ background:#fff8db; border:4px solid var(--maize); border-radius:16px; padding:22px 30px; }}
.add li b {{ color:var(--blue); }}
.steps {{ display:flex; flex-direction:column; gap:0; }}
.step {{ border-radius:18px; padding:14px 22px; font-size:40px; line-height:1.15; }}
.step b {{ display:block; font-size:47px; }}
.down {{ text-align:center; font-size:44px; color:var(--blue); line-height:1; margin:9px 0; }}
.ours {{ background:var(--maize); }} .dov {{ background:var(--blue); color:#fff; }} .ext {{ background:#e3e7ec; }}
.eval {{ background:#fff; border:6px solid var(--green); }}
.key {{ font-size:26px; color:var(--mute); margin-top:12px; }}
.key span {{ display:inline-block; width:30px; height:22px; border-radius:5px; vertical-align:-3px; margin:0 8px 0 18px; }}
.envs {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; }}
.envs img {{ height:640px; object-fit:cover; }}
.cards {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:34px; }}
.card {{ border:5px solid; border-radius:18px; padding:12px 18px 14px; text-align:center; }}
.card .what {{ font-size:38px; font-weight:700; line-height:1.15; }}
.card .nums {{ display:flex; justify-content:space-around; align-items:baseline; margin-top:6px; }}
.card .nums div {{ font-size:74px; font-weight:800; line-height:1.0; }}
.card .nums span {{ display:block; font-size:28px; font-weight:600; color:var(--mute); margin-top:4px; }}
.geo {{ border-color:var(--blue); }} .geo .nums div {{ color:var(--blue); font-size:50px; }}
.geo .arrowv {{ font-size:46px; color:var(--mute); font-weight:600; }}
.take {{ background:var(--pale); border-left:16px solid var(--blue); border-radius:12px; padding:26px 34px; font-size:46px; }}
.take ol {{ margin:0; padding-left:52px; }} .take li {{ margin-bottom:12px; }}
.refs {{ font-size:28px; line-height:1.25; color:#333; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:26px; align-items:start; margin-top:18px; }}
.lbl {{ display:flex; flex-direction:column; align-items:center; gap:6px; }}
.lbl span {{ order:-1; font-size:28px; font-weight:700; padding:1px 12px; border-radius:8px; background:#fff; line-height:1.2; }}
.lbl .redt {{ color:#b42318; border:3px solid #b42318; }}
.lbl .pct {{ color:var(--blue); border:3px solid var(--blue); }}
.endrow {{ display:grid; grid-template-columns:1.25fr 1fr; gap:40px; align-items:start; }}
.refs3 ol {{ columns:2; column-gap:40px; }}
.limits {{ background:var(--pale); border-left:12px solid var(--blue); border-radius:10px; padding:12px 24px; font-size:30px; }}
.limits ul {{ padding-left:34px; }} .limits li {{ margin-bottom:8px; }}
.e0pair img {{ max-height:720px; object-fit:contain; background:#fff; }}
.cards4 {{ display:grid; grid-template-columns:1.15fr 1fr 1fr 1fr; gap:26px; }}
.roomrow {{ display:flex; justify-content:center; align-items:center; gap:{gap}px; }}
.roomrow img.red {{ border:4px solid #8a8f96; border-radius:0; }}
.roomrow img.pc {{ border:3px solid #8a8f96; border-radius:0; }}
.room {{ border:6px solid var(--blue); border-radius:12px; }}
.roomrow img {{ width:auto; }}
.rowlab {{ font-size:40px; font-weight:800; color:var(--blue); margin:14px 0 8px; border-left:12px solid var(--maize); padding-left:16px; }}
.refs3 {{ font-size:28px; }}
.refs3 ol {{ columns:2; column-gap:50px; }}
.wide {{ display:flex; align-items:center; justify-content:space-around; }}
.wide .what {{ font-size:40px; }}
.pair .lab {{ font-size:30px; font-weight:700; color:var(--blue); margin-bottom:6px; }}
.mbot {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; align-items:center; margin-top:20px; }}
.refs ol {{ margin:0; padding-left:40px; }} .refs li {{ margin-bottom:5px; break-inside:avoid; }}
</style></head><body>
<header>
  <img class="logo" src="figures/um_logo.png" alt="University of Michigan">
  <div class="title">
    <h1>LiteMap: Open-Vocabulary Semantic Mapping<br>with One Camera and a 2D Lidar</h1>
    <div class="sub">DovSG's object mapping on a low-cost MBot, with no depth camera</div>
    <div class="auth">{authors}</div>
  </div>
  <div class="course"><b>ROB 535</b><br>Self-Driving Cars<br><b style="font-size:44px;color:#fff">Michigan Engineering</b><br>Fall 2026</div>
  <div class="qr"><img src="figures/qr.png" alt="QR code: github.com/shaunak-roy/LiteMap"><span>Code on GitHub</span></div>
</header>

<main>
<div class="col bigtext">
  <section>
    <div class="area">1 &middot; BACKGROUND</div>
    <h2>What is DovSG?</h2>
    <p><b>DovSG</b> [1] gives a robot a 3D memory of its room: every object with an <b>open-vocabulary name</b> and a
    <b>position</b>, so it can be told &ldquo;go to the bucket&rdquo;.</p>
    <p>It outlines objects in each frame and merges them in 3D <span style="white-space:nowrap">[3-6]</span>. It needs an <b>RGB-D camera</b>.</p>
    <img src="figures/dovsg_frame.jpg" alt="DovSG perception on one of our frames">
    <p class="cap">DovSG on our robot&rsquo;s camera <span style="white-space:nowrap">[3-6]</span>.</p>
  </section>
  <section>
    <h2>What we add</h2>
    <div class="add"><ul>
      <li><b>DovSG on a low-cost robot:</b> one camera + 2D lidar, no depth camera.</li>
      <li><b>Distance from a single photo:</b> an AI model [2] guesses how far things are, but from our low camera
      it guesses about 3&times; too far. We fix every photo using the lidar.</li>
      <li><b>Lidar instead of visual tracking</b> for the robot&rsquo;s poses.</li>
      <li><b>Tested against reality:</b> every object in two rooms checked by hand.</li>
    </ul></div>
  </section>
</div>

<div class="col">
  <section>
    <div class="area">2 &middot; METHOD</div>
    <h2>How it works</h2>
    <div class="steps">
      <div class="step ext"><b>Drive the MBot</b>photos, 2D lidar, wheel odometry</div><div class="down">&#9660;</div>
      <div class="step ours"><b>Lidar scan matching</b>poses without drift [8]</div><div class="down">&#9660;</div>
      <div class="step ours"><b>Depth from one photo</b>Depth Anything V2 [2] + lidar</div><div class="down">&#9660;</div>
      <div class="step ours"><b>3D map</b>fuse all frames (TSDF) [7]</div><div class="down">&#9660;</div>
      <div class="step dov"><b>DovSG [1]</b>tag &rarr; box &rarr; mask &rarr; 3D objects</div>
    </div>
    <div class="key"><span class="ours"></span>ours<span class="dov"></span>DovSG, unmodified<span class="ext"></span>robot</div>
  </section>
  <section>
    <h2 style="font-size:56px;white-space:nowrap">Our setup: the MBot</h2>
    <div class="pair" style="margin-top:0;gap:16px"><img src="figures/mbot.png" alt="The MBot, front"><img src="figures/mbot_2.png" alt="The MBot, side"></div>
    <p class="cap">ROB 550 MBot: 2D lidar on top, camera 7 cm above the floor.</p>
  </section>
  <section>
    <h2 style="font-size:56px;white-space:nowrap">Depth Anything V2 [2]</h2>
    <img src="figures/depth_example.png" alt="Depth Anything V2 output and the photo with lidar points">
    <p class="cap"><b>network</b> = Depth Anything alone, <b>true</b> = lidar, <b>ours</b> = the same output
    rescaled per photo with the lidar.</p>
  </section>
</div>

<div class="col">
  <section>
    <div class="area">3 &middot; TEST ROOMS</div>
    <h2>Maze</h2>
    <img class="room" src="figures/maze_photo.png" alt="The maze with 10 objects">
    <p class="cap">Maze with 10 placed objects.</p>
  </section>
  <section>
    <h2>Lab room</h2>
    <img class="room" src="figures/room_photo.png" alt="The lab room">
    <p class="cap">The robot starts at the tool cabinet and drives the room.</p>
  </section>
</div>

<div class="col">
  <section>
    <div class="area">4 &middot; RESULTS</div>
    <h2>Accurate maps; objects found, but often named wrong</h2>
    <div class="cards4">
      <div class="card geo"><div class="what">drift at the end of the run</div>
        <div class="nums"><div>{dr_s_o}&rarr;{dr_s_c}<span>maze, cm</span></div><div>{dr_r_o}&rarr;{dr_r_c}<span>lab room, cm</span></div></div></div>
      <div class="card" style="border-color:var(--green)"><div class="what">found objects that are real</div>
        <div class="nums"><div style="color:var(--green)">{es_real}%<span>maze</span></div><div style="color:var(--green)">{er_real}%<span>lab room</span></div></div></div>
      <div class="card" style="border-color:var(--orange)"><div class="what">objects named correctly</div>
        <div class="nums"><div style="color:var(--orange)">{es_right}%<span>maze</span></div><div style="color:var(--orange)">{er_right}%<span>lab room</span></div></div></div>
      <div class="card" style="border-color:var(--red)"><div class="what">&ldquo;bin&rdquo; labels correct</div>
        <div class="nums"><div style="color:var(--red)">{es_bins}<span>maze</span></div><div style="color:var(--red)">{er_bins}<span>lab room</span></div></div></div>
    </div>
    <div class="rowlab">Maze</div>
    <div class="roomrow"><div class="lbl"><img class="red" src="figures/poses_maze_a.png" alt="Maze, wheel odometry" style="height:{h_maze}px"><span class="redt">wheel odometry</span></div>
      <div class="lbl"><img class="red" src="figures/poses_maze_b.png" alt="Maze, lidar poses" style="height:{h_maze}px"><span class="redt">our lidar poses</span></div>
      <div class="lbl"><img class="pc" src="figures/e0_maze_a.png" alt="Maze, ground truth" style="height:{h_maze}px"><span class="pct">true object</span></div>
      <div class="lbl"><img class="pc" src="figures/e0_maze_b.png" alt="Maze, DovSG" style="height:{h_maze}px"><span class="pct">DovSG&rsquo;s name</span></div></div>
    <div class="rowlab">Lab room</div>
    <div class="roomrow"><img class="red" src="figures/poses_room_a.png" alt="Lab room, wheel odometry" style="height:{h_lab}px">
      <img class="red" src="figures/poses_room_b.png" alt="Lab room, lidar poses" style="height:{h_lab}px">
      <img class="pc" src="figures/e0_room_a.png" alt="Lab room, ground truth" style="height:{h_lab}px">
      <img class="pc" src="figures/e0_room_b.png" alt="Lab room, DovSG" style="height:{h_lab}px"></div>
  </section>
  <section class="endrow">
    <div class="limits">
      <div class="area">5 &middot; LIMITATIONS</div>
      <ul>
        <li><b>Names are the weak link:</b> DovSG finds real objects but often names them wrong, and splits some into copies.</li>
        <li><b>Depth needs the lidar:</b> our camera is 2D, so on its own it cannot measure distance; the fix uses lidar points.</li>
        <li><b>Small test:</b> each room was driven once, and every object was checked by one person.</li>
      </ul>
    </div>
    <div class="refs refs3">
      <div class="area">6 &middot; REFERENCES</div>
      <ol>
        <li>Z. Yan et al., &ldquo;DovSG,&rdquo; IEEE RA-L, 2025.</li>
        <li>L. Yang et al., &ldquo;Depth Anything V2,&rdquo; NeurIPS, 2024.</li>
        <li>Y. Zhang et al., &ldquo;Recognize Anything (RAM),&rdquo; CVPRW, 2024.</li>
        <li>S. Liu et al., &ldquo;Grounding DINO,&rdquo; ECCV, 2024.</li>
        <li>N. Ravi et al., &ldquo;SAM 2,&rdquo; ICLR, 2025.</li>
        <li>A. Radford et al., &ldquo;CLIP,&rdquo; ICML, 2021.</li>
        <li>Q.-Y. Zhou et al., &ldquo;Open3D,&rdquo; 2018.</li>
        <li>S. Kohlbrecher et al., &ldquo;Hector SLAM,&rdquo; SSRR, 2011.</li>
      </ol>
    </div>
  </section>
</div>
</main>
</body></html>
"""

if __name__ == "__main__":
    main()
