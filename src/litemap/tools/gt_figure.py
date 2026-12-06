"""Poster figure: the hand-labelled ground truth on the real-colour fused cloud, from above.

Background: cloud_tsdf/cloud.ply (the poster's cloud) in its own camera colours; each 2 cm cell
shows its highest point, so table tops and objects are seen as from a ceiling camera.
Left panel  "What is really there": every ground-truth object (review CSV verdict correct /
            wrong_class / added), labelled with its true class. Marker colour = how DovSG did:
            green it found it and named it right, orange it found it but named it wrong.
Right panel "What DovSG called it": every DovSG detection at its position with DovSG's class.
            green right, orange wrong class, red not a real object, grey duplicate.
Same-class markers closer than --group m share one label ("cart x5") so the figure stays readable.

  python3 -m litemap.tools.gt_figure --gt data/room_run1_objects_gt.csv --cloud outputs/room_run1_vitl/cloud_tsdf/cloud.ply --out outputs/room_run1_gt_review/gt_on_cloud.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

HIGHLIGHT = set()  # ground-truth row ids to label (empty = label everything)
STATUS = {  # verdict -> (colour, legend text) for the DovSG panel
    "correct": ("#1a9850", "named right"),
    "wrong_class": ("#f28e2b", "real object, wrong name"),
    "not_real": ("#d62728", "not a real object"),
    "duplicate": ("#7f7f7f", "duplicate of another detection"),
}


def read_cloud(path):
    raw = Path(path).read_bytes()
    h = raw.index(b"end_header\n")
    head = raw[:h].decode().split("\n")
    props = [ln.split() for ln in head if ln.startswith("property")]
    tmap = {"float": "<f4", "uchar": "u1", "ushort": "<u2", "int": "<i4", "double": "<f8", "uint": "<u4"}
    dt = np.dtype([(p[2], tmap[p[1]]) for p in props])
    v = np.frombuffer(raw[h + len(b"end_header\n"):], dtype=dt)
    return np.stack([v["x"], v["y"], v["z"]], 1), np.stack([v["red"], v["green"], v["blue"]], 1)


def raster(xyz, rgb, lo, hi, res, zmax):
    keep = xyz[:, 2] < zmax
    xyz, rgb = xyz[keep], rgb[keep]
    W, H = int(np.ceil((hi[0] - lo[0]) / res)), int(np.ceil((hi[1] - lo[1]) / res))
    ix = ((xyz[:, 0] - lo[0]) / res).astype(int)
    iy = ((xyz[:, 1] - lo[1]) / res).astype(int)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ix, iy, z, c = ix[ok], iy[ok], xyz[ok, 2], rgb[ok]
    order = np.argsort(z)                                   # later (higher) points overwrite
    img = np.full((H, W, 3), 255, np.uint8)
    img[iy[order], ix[order]] = c[order]
    # fill one-cell gaps so the cloud reads as surfaces
    hole = (img == 255).all(2)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        sh = np.roll(img, (dy, dx), (0, 1))
        fill = hole & ~(sh == 255).all(2)
        img[fill] = sh[fill]
        hole &= ~fill
    return img[::-1]                                        # row 0 = top = largest y


def groups(items, dist):
    """items: list of (x, y, label, colour). Union same label+colour within dist."""
    n = len(items)
    par = list(range(n))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if items[i][2] == items[j][2] and items[i][3] == items[j][3] and \
                    np.hypot(items[i][0] - items[j][0], items[i][1] - items[j][1]) < dist:
                par[f(i)] = f(j)
    out = {}
    for i in range(n):
        out.setdefault(f(i), []).append(i)
    return list(out.values())


def place_labels(ax, fig, anchors, texts, colours):
    """Greedy: try offsets around each anchor, keep the first whose box hits no earlier box."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    from matplotlib.transforms import Bbox
    # markers are obstacles too, so labels never cover a dot
    placed = [Bbox.from_bounds(px - 5, py - 5, 10, 10)
              for px, py in ax.transData.transform(np.array(ALL_PTS))]
    hard = []                                               # labels + legend strip: much worse to cover
    if ARGS.fit_inside:                                     # legend + scale bar live in the bottom strip
        axb = ax.get_window_extent(r)
        hard.append(Bbox.from_extents(axb.x0, axb.y0, axb.x1, axb.y0 + 0.17 * axb.height))
        placed.append(hard[-1])
    to_data = ax.transData.inverted()
    pt2px = fig.dpi / 72.0
    dirs = ((1, 0.5), (1, -0.5), (-1, 0.5), (-1, -0.5), (0.3, 1), (0.3, -1),
            (1, 1.2), (-1, 1.2), (1, -1.2), (-1, -1.2))
    fs = ARGS.label_size
    sc = max(1.0, fs / 7.5) ** 0.7                          # bigger labels sit a bit further out
    lw = 1.0 if fs <= 8 else 2.0
    cand = [(dx * rad * sc, dy * rad * sc) for rad in (14, 26, 40, 56, 74, 95, 120) for dx, dy in dirs]
    order = np.argsort([-a[1] for a in anchors])
    for k in order:
        (x, y), t, c = anchors[k], texts[k], colours[k]
        best, first, least = None, None, None
        for dx, dy in cand:
            # measured without a leader line: the arrow would inflate the box and block everything
            a = ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fs,
                            ha="left" if dx >= 0 else "right", va="center",
                            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=c, lw=lw, alpha=0.92),
                            zorder=6)
            bb = a.get_window_extent(r).expanded(1.12, 1.35)
            if first is None:
                first = (dx, dy, bb)
            a.remove()
            axbb = ax.get_window_extent(r)
            inside = (bb.x0 >= axbb.x0 + 4 and bb.x1 <= axbb.x1 - 4 and
                      bb.y0 >= axbb.y0 + 4 and bb.y1 <= axbb.y1 - 4)
            if inside and not any(bb.overlaps(p) for p in placed):
                best = (dx, dy, bb)
                break
            if inside and ARGS.fit_inside:                    # crowded fallback: fewest overlaps, inside
                n_hit = sum(bb.overlaps(p) for p in placed) + 100 * sum(bb.overlaps(p) for p in hard)
                if least is None or n_hit < least[0]:
                    least = (n_hit, (dx, dy, bb))
        if best is None and least is not None:
            best = least[1]
        dx, dy, bb = best or first                            # crowded: closest spot, accept overlap
        ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fs,
                    ha="left" if dx >= 0 else "right", va="center",
                    fontweight="bold" if fs > 8 else "normal",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=c, lw=lw, alpha=0.92), zorder=6)
        ax0 = ax.transData.transform((x, y))
        lx, ly = to_data.transform((ax0[0] + dx * pt2px, ax0[1] + dy * pt2px))
        ax.plot([x, lx], [y, ly], color=c, lw=0.8 * lw, zorder=5.5)
        placed.append(bb)
        hard.append(bb)


def panel(ax, fig, img, extent, items, title):
    global ALL_PTS
    """Axes already hold the image and the final layout (see main): labels are placed in pixels."""
    ALL_PTS = [(it[0], it[1]) for it in items]
    gs = groups(items, ARGS.group)
    anchors, texts, cols = [], [], []
    for g in gs:
        xs = np.array([items[i][0] for i in g])
        ys = np.array([items[i][1] for i in g])
        lab, col = items[g[0]][2], items[g[0]][3]
        big = ARGS.label_size > 8
        ax.scatter(xs, ys, s=60 if big else 34, c=col, edgecolors="white", linewidths=1.0, zorder=5)
        if HIGHLIGHT and not any(items[i][4] in HIGHLIGHT for i in g):
            continue                                        # dot only, no label
        anchors.append((xs.mean(), ys.mean()))
        texts.append(f"{lab} x{len(g)}" if len(g) > 1 else lab)
        cols.append(col)
    place_labels(ax, fig, anchors, texts, cols)


def poster(fig_args, out):
    """Poster version: big headline, pipeline as boxes and arrows, three big numbers, the two maps
    with short titles and large legends, a 2 m scale bar instead of axes."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    img, extent, left, right, rows, nv = fig_args
    ndet = sum(nv.values())
    bins = [r for r in rows if r.get("pred_cls", "").lower() in ("bin", "trash can", "storage bin")]
    bins_ok = sum(r.get("verdict") == "correct" for r in bins)

    W, MAP, BAN = 17.0, 13.0, 6.7                          # inches: width, map rows, banner on top
    H = MAP + BAN
    fig, axs = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    Y = lambda inch_from_top: 1 - inch_from_top / H        # noqa: E731

    fig.text(0.5, Y(0.45), "Does DovSG name the objects in our room correctly?",
             fontsize=34, fontweight="bold", ha="center", va="center")

    # pipeline strip
    steps = [("Camera\nframe", "#e8e8e8"), ("RAM\nwhat is in it", "#dbe9f6"),
             ("Grounding DINO\nbox + name", "#dbe9f6"), ("SAM 2\noutline to 3D", "#e5f2e0"),
             ("CLIP\njoin views", "#e5f2e0"), ("3D object\nwith a name", "#fde9d2")]
    bw, gap = 0.135, 0.028
    x = 0.5 - (len(steps) * bw + (len(steps) - 1) * gap) / 2
    yb, hb = Y(2.25), 1.05 / H
    for k, (t, col) in enumerate(steps):
        fig.patches.append(FancyBboxPatch((x, yb), bw, hb, boxstyle="round,pad=0.004,rounding_size=0.012",
                                          transform=fig.transFigure, fc=col, ec="#444", lw=1.5))
        name, what = t.split("\n")
        fig.text(x + bw / 2, yb + 0.64 * hb, name, fontsize=17, fontweight="bold", ha="center", va="center")
        fig.text(x + bw / 2, yb + 0.28 * hb, what, fontsize=17, ha="center", va="center", color="black")
        if k < len(steps) - 1:
            fig.patches.append(FancyArrowPatch((x + bw + 0.003, yb + hb / 2), (x + bw + gap - 0.003, yb + hb / 2),
                                               transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22,
                                               color="#444", lw=2))
        x += bw + gap

    # three big numbers
    tiles = [(f"{100 * (nv['correct'] + nv['wrong_class']) / ndet:.0f}%", "are real objects", "#1a9850"),
             (f"{100 * nv['correct'] / ndet:.0f}%", "get the right name", "#f28e2b"),
             (f"{bins_ok} of {len(bins)}", "'bins' that were bins", "#d62728")]
    tw, tg = 0.27, 0.035
    x = 0.5 - (3 * tw + 2 * tg) / 2
    yt, ht = Y(5.55), 2.75 / H
    for big, small, col in tiles:
        fig.patches.append(FancyBboxPatch((x, yt), tw, ht, boxstyle="round,pad=0.004,rounding_size=0.015",
                                          transform=fig.transFigure, fc="white", ec=col, lw=4))
        fig.text(x + tw / 2, yt + 0.62 * ht, big, fontsize=64, fontweight="bold", color=col,
                 ha="center", va="center")
        fig.text(x + tw / 2, yt + 0.18 * ht, small, fontsize=24, ha="center", va="center")
        x += tw + tg

    titles = ("What is really there (by hand)", "What DovSG called it")
    for ax, t in zip(axs, titles):
        ax.imshow(img, extent=extent, interpolation="nearest")
        ax.set_aspect("equal")
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_title(t, fontsize=24, fontweight="bold", pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#999")
        x0, y0 = extent[1] - 2.6, extent[2] + 0.45      # 2 m scale bar, bottom right
        ax.plot([x0, x0 + 2], [y0, y0], color="k", lw=4, solid_capstyle="butt")
        ax.text(x0 + 1, y0 + 0.2, "2 m", fontsize=16, ha="center", va="bottom", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, Y(6.05)))
    panel(axs[0], fig, img, extent, left, titles[0])
    panel(axs[1], fig, img, extent, right, titles[1])

    dot = lambda c, t: Line2D([], [], marker="o", ls="", mfc=c, mec="w", mew=1.5, ms=18, label=t)  # noqa: E731
    axs[0].legend(handles=[dot(STATUS["correct"][0], "DovSG named it right"),
                           dot(STATUS["wrong_class"][0], "DovSG named it wrong")],
                  loc="lower left", fontsize=17, framealpha=0.95, borderpad=0.7, handletextpad=0.4)
    axs[1].legend(handles=[dot(STATUS["correct"][0], f"Right name ({nv['correct']})"),
                           dot(STATUS["wrong_class"][0], f"Wrong name ({nv['wrong_class']})"),
                           dot(STATUS["not_real"][0], f"Not a real object ({nv['not_real']})"),
                           dot(STATUS["duplicate"][0], f"Duplicate ({nv['duplicate']})")],
                  loc="lower left", fontsize=17, framealpha=0.95, borderpad=0.7, handletextpad=0.4)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=float, default=0.02)
    ap.add_argument("--zmax", type=float, default=1.6, help="drop points above, m")
    ap.add_argument("--group", type=float, default=0.6, help="share a label within this distance, m")
    ap.add_argument("--stats", action="store_true", help="big headline numbers above the panels (poster)")
    ap.add_argument("--highlight", default="",
                    help="comma-separated ground-truth row ids (p_1,...): label only these, every dot is still drawn")
    ap.add_argument("--label-size", type=float, default=7.5)
    ap.add_argument("--fit-inside", action="store_true",
                    help="when no free spot exists, put the label inside the panel where it overlaps "
                         "least (default off: room_run1's approved figures were made without it)")
    ARGS = a = ap.parse_args()
    global HIGHLIGHT
    HIGHLIGHT = {s.strip() for s in a.highlight.split(",") if s.strip()}

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "none"          # .svg/.pdf keep text as editable text
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with open(a.gt, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    xyz, rgb = read_cloud(a.cloud)
    lo = np.percentile(xyz[:, :2], 0.3, 0) - 0.6
    hi = np.percentile(xyz[:, :2], 99.7, 0) + 0.6
    img = raster(xyz, rgb, lo, hi, a.res, a.zmax)
    extent = (lo[0], lo[0] + img.shape[1] * a.res, lo[1], lo[1] + img.shape[0] * a.res)

    real = [r for r in rows if (r.get("verdict") or "added") in ("correct", "wrong_class", "added")]
    left = [(float(r["x"]), float(r["y"]), r["cls"],
             STATUS["correct"][0] if r.get("verdict") == "correct" else
             STATUS["wrong_class"][0] if r.get("verdict") == "wrong_class" else "#6a3d9a", r["id"])
            for r in real]
    right = [(float(r["x"]), float(r["y"]), r["pred_cls"], STATUS[r["verdict"]][0], r["id"])
             for r in rows if r.get("pred_cls") and r.get("verdict") in STATUS]

    nv = {k: sum(r.get("verdict") == k for r in rows) for k in STATUS}
    if a.stats:
        poster(fig_args=(img, extent, left, right, rows, nv), out=a.out)
        return
    fig, axs = plt.subplots(1, 2, figsize=(17, 13), sharey=True)
    top = 0.955
    titles = (f"What is really in the room (ground truth, {len(real)} objects)",
              f"What DovSG named each thing: RAM + Grounding DINO label ({len(right)} 3D objects)")
    for ax, t in zip(axs, titles):
        ax.imshow(img, extent=extent, interpolation="nearest")
        ax.set_aspect("equal")
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_title(t, fontsize=12, fontweight="bold")
        ax.set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    fig.text(0.5, top + 0.25 / 13, "room_run1 from above: fused depth cloud in its real camera colours. Left: labelled by "
             "hand. Right: DovSG, where RAM tags each frame, Grounding DINO boxes and names objects from those tags,\nSAM 2 "
             "cuts each mask, depth lifts it to 3D, and CLIP features + 3D overlap merge the views of one object. "
             "'x5' = five of the same thing close together",
             fontsize=11.5, ha="center", va="center")
    fig.tight_layout(rect=(0, 0, 1, top))                  # final layout before labels are placed
    panel(axs[0], fig, img, extent, left, titles[0])
    panel(axs[1], fig, img, extent, right, titles[1])
    h1 = [Line2D([], [], marker="o", ls="", mfc=STATUS["correct"][0], mec="w", ms=8,
                 label="DovSG found it, right name (RAM + G-DINO)"),
          Line2D([], [], marker="o", ls="", mfc=STATUS["wrong_class"][0], mec="w", ms=8,
                 label="DovSG found it, wrong name (RAM + G-DINO)")]
    axs[0].legend(handles=h1, loc="lower left", fontsize=9, framealpha=0.95)
    h2 = [Line2D([], [], marker="o", ls="", mfc=c, mec="w", ms=8, label=f"{t} ({nv[k]})")
          for k, (c, t) in STATUS.items()]
    axs[1].legend(handles=h2, loc="lower left", fontsize=9, framealpha=0.95)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
