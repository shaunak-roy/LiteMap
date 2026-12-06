"""E0 poster figure with photos: gt_figure.py's two maps (kept pixel for pixel), the real room's
photos as a third column on the right, and the header (title, pipeline, three numbers) redrawn
across all three columns in gt_figure.py's style. Numbers are recomputed from the review CSV the
same way gt_figure.py does.

  python3 poster/e0_with_photos.py --gt data/small_run1_objects_gt.csv \
      --maps outputs/small_run1_e0/figures/E0_gt_vs_dovsg_on_cloud_poster_highlights.png \
      --photos outputs/small_run1_setup/setup_2.jpg outputs/small_run1_setup/setup_1.jpg \
      --out outputs/small_run1_E0_poster_with_photos.png
"""
import argparse
import csv
import io
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DPI = 170                                           # gt_figure.py saves at 170 dpi


def maps_part(path, min_band=40):
    """The panel rows of a gt_figure poster PNG: everything below the white band under the tiles."""
    im = cv2.imread(str(path))
    blank = (im > 245).all(2).all(1)
    runs, s = [], None
    for y, b in enumerate(blank):
        if b and s is None:
            s = y
        if not b and s is not None:
            runs.append((s, y))
            s = None
    H = len(blank)
    band = [r for r in runs if r[0] > 0.2 * H and r[1] < 0.6 * H and r[1] - r[0] >= min_band]
    if not band:
        raise SystemExit("could not find the band between tiles and maps")
    return im[band[0][1] - 10:]


def render(fig):
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, format="png", facecolor="white")
    plt.close(fig)
    return cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def header(width_px, rows, n_maze):
    nv = {k: sum(r.get("verdict") == k for r in rows) for k in ("correct", "wrong_class", "not_real", "duplicate")}
    ndet = sum(nv.values())
    bins = [r for r in rows if r.get("pred_cls", "").lower() in ("bin", "trash can", "storage bin")]
    bins_ok = sum(r.get("verdict") == "correct" for r in bins)
    W, H = width_px / DPI, 5.75
    fig = plt.figure(figsize=(W, H))
    Y = lambda inch: 1 - inch / H  # noqa: E731
    fig.text(0.5, Y(0.45), "Does DovSG name the objects in our room correctly?",
             fontsize=40, fontweight="bold", ha="center", va="center")
    steps = [("Camera", "frame", "#e8e8e8"), ("RAM", "what is in it", "#dbe9f6"),
             ("Grounding DINO", "box + name", "#dbe9f6"), ("SAM 2", "outline to 3D", "#e5f2e0"),
             ("CLIP", "join views", "#e5f2e0"), ("3D object", "with a name", "#fde9d2")]
    gap = 0.03
    bw = (0.94 - gap * (len(steps) - 1)) / len(steps)
    x, yb, hb = 0.03, Y(2.85), 1.85 / H
    for k, (name, what, col) in enumerate(steps):
        fig.patches.append(FancyBboxPatch((x, yb), bw, hb, boxstyle="round,pad=0.004,rounding_size=0.01",
                                          transform=fig.transFigure, fc=col, ec="#444", lw=1.5))
        fig.text(x + bw / 2, yb + 0.64 * hb, name, fontsize=27, fontweight="bold", ha="center", va="center")
        fig.text(x + bw / 2, yb + 0.28 * hb, what, fontsize=27, ha="center", va="center")
        if k < len(steps) - 1:
            fig.patches.append(FancyArrowPatch((x + bw + 0.003, yb + hb / 2), (x + bw + gap - 0.003, yb + hb / 2),
                                               transform=fig.transFigure, arrowstyle="-|>", mutation_scale=30,
                                               color="#444", lw=2))
        x += bw + gap
    tiles = [(f"{100 * (nv['correct'] + nv['wrong_class']) / ndet:.0f}%", "are real objects", "#1a9850"),
             (f"{100 * nv['correct'] / ndet:.0f}%", "get the right name", "#f28e2b"),
             (f"{bins_ok} of {len(bins)}", "'bins' that were bins", "#d62728")]
    tg = 0.04
    tw = (0.84 - 2 * tg) / 3
    x, yt, ht = 0.08, Y(5.45), 2.2 / H
    for big, small, col in tiles:
        fig.patches.append(FancyBboxPatch((x, yt), tw, ht, boxstyle="round,pad=0.004,rounding_size=0.012",
                                          transform=fig.transFigure, fc="white", ec=col, lw=4))
        fig.text(x + tw / 2, yt + 0.62 * ht, big, fontsize=54, fontweight="bold", color=col, ha="center", va="center")
        fig.text(x + tw / 2, yt + 0.18 * ht, small, fontsize=23, ha="center", va="center")
        x += tw + tg
    return render(fig)


def photo_column(paths, height_px, title):
    """Photos stacked to fill height_px (title on top), all the same width."""
    title_h = 70
    ims = [cv2.imread(str(p)) for p in paths]
    gap = 14
    avail = height_px - title_h - gap * (len(ims) - 1) - 20
    # common width w so that sum(h_i) = avail, h_i = w * aspect_i
    w = int(avail / sum(im.shape[0] / im.shape[1] for im in ims))
    col = np.full((height_px, w + 40, 3), 255, np.uint8)
    t = np.full((title_h, w + 40, 3), 255, np.uint8)
    fig = plt.figure(figsize=((w + 40) / DPI, title_h / DPI))
    fig.text(0.5, 0.45, title, fontsize=24, fontweight="bold", ha="center", va="center")
    t = cv2.resize(render(fig), (w + 40, title_h))
    col[:title_h] = t
    y = title_h
    for im in ims:
        h = int(round(w * im.shape[0] / im.shape[1]))
        r = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(r, (0, 0), (w - 1, h - 1), (153, 153, 153), 2)
        col[y:y + h, 20:20 + w] = r
        y += h + gap
    return col


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--maps", required=True, help="gt_figure.py --stats poster PNG")
    ap.add_argument("--photos", nargs="+", required=True)
    ap.add_argument("--photo-title", default="The real maze (photos)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.gt) as fh:
        rows = list(csv.DictReader(fh))
    n_maze = sum(r["cls"] == "maze wall" and r["verdict"] in ("correct", "wrong_class") for r in rows)
    maps = maps_part(a.maps)
    photos = photo_column(a.photos, maps.shape[0], a.photo_title)
    body = np.hstack([maps, photos])
    head = header(body.shape[1], rows, n_maze)
    head = cv2.resize(head, (body.shape[1], int(head.shape[0] * body.shape[1] / head.shape[1])))
    out = np.vstack([head, body])
    out = cv2.copyMakeBorder(out, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, out)
    print(f"wrote {a.out}  ({out.shape[1]}x{out.shape[0]} px)")


if __name__ == "__main__":
    main()
