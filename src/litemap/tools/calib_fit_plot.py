"""Calibration fit figure: per frame, anchors (network Z vs true Z) and the fitted curve.

Uses calibrate.py's own anchors and final model (fit_full: logpwl_fw with fallbacks), so the
curve drawn is the one --apply used for that frame. Writes:
    fit_grid.png     one panel per frame: lidar anchors (orange), floor anchors (blue),
                     fitted curve (black), identity (grey dashed)
    depth_grid.png   photo | raw network depth | calibrated depth, for the first --show frames

  python3 -m litemap.tools.calib_fit_plot --run data/small_run1 --depth outputs/small_run1_vitl/depth_mm --n 10 --out outputs/small_run1_vitl/calib
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from litemap.data import DEFAULT_MOUNT, Run
from litemap.depth.calibrate import fit_full, floor_anchors, lidar_anchors, load_depth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--mount", default=str(DEFAULT_MOUNT))
    ap.add_argument("--depth", required=True, help="raw network depth_mm folder")
    ap.add_argument("--n", type=int, default=10, help="frames, spread evenly over non-turning frames")
    ap.add_argument("--frames", type=int, nargs="*")
    ap.add_argument("--show", type=int, default=4, help="frames in depth_grid.png")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = Run(a.run, a.mount)
    dep, out = Path(a.depth), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cam = run.mount.raw["camera"]
    h, pitch = cam["z"], np.deg2rad(cam["pitch_deg"])
    ok = ~run.turning_mask() & np.array([(dep / f"{int(i):06d}.png").exists() for i in run.idx])
    frames = a.frames or [int(run.idx[k]) for k in np.flatnonzero(ok)[np.linspace(0, ok.sum() - 1, a.n).astype(int)]]

    fig, axs = plt.subplots(2, (len(frames) + 1) // 2, figsize=(3.2 * ((len(frames) + 1) // 2), 6.6),
                            squeeze=False)
    shown = []
    for ax, i in zip(axs.flat, frames):
        f = run.frame(i, load_rgb=False)
        f.rgb = np.zeros((480, 640, 3), np.uint8)
        d = load_depth(dep / f"{i:06d}.png")
        _, _, lz, ln = lidar_anchors(f, d)
        _, _, fz, fn = floor_anchors(f, d, h, pitch)
        r = fit_full(f, d, h, pitch)
        ax.scatter(ln, lz, s=6, c="#e07b00", label=f"lidar ({len(lz)})")
        if len(fz):
            ax.scatter(fn, fz, s=4, c="#1f6fb4", alpha=0.5, label=f"floor ({len(fz)})")
        allz = np.concatenate([ln, fn]) if len(fn) else ln
        lim = max(0.5, float(np.nanmax(np.concatenate([allz, lz]))) * 1.1) if len(allz) else 4
        xs = np.linspace(0.05, lim, 200)
        ax.plot(xs, xs, "--", c="#999", lw=1)
        if r:
            ax.plot(xs, r[1](xs), c="k", lw=1.6, label=r[0])
            if len(lz):
                rel = np.abs(r[1](ln) - lz) / lz
                ax.set_title(f"frame {i}: lidar err {np.nanmedian(rel) * 100:.1f}%", fontsize=9)
            shown.append((i, d, r))
        else:
            ax.set_title(f"frame {i}: no fit", fontsize=9)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, loc="upper left")
    for ax in list(axs.flat)[len(frames):]:
        ax.axis("off")
    fig.supxlabel("network depth Z_net (m)", fontsize=9)
    fig.supylabel("true depth Z (m)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fit_grid.png", dpi=150)

    rows = []
    for i, d, (name, fn_) in shown[:: max(1, len(shown) // a.show)][: a.show]:
        rgb = cv2.imread(str(run.root / "frames" / run.files[run._pos[i]]))
        z = fn_(d)

        def col(x):
            t = np.clip(255 * (1 - np.nan_to_num(x, nan=5.0) / 5.0), 0, 255).astype(np.uint8)
            c = cv2.applyColorMap(t, cv2.COLORMAP_TURBO)
            c[~np.isfinite(x)] = 0
            return c
        row = np.hstack([rgb, col(d), col(z)])
        for txt, x0 in ((f"frame {i}", 8), ("raw network", 648), (f"calibrated ({name})", 1288)):
            for c_, t_ in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                cv2.putText(row, txt, (x0, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c_, t_, cv2.LINE_AA)
        rows.append(row)
    if rows:
        cv2.imwrite(str(out / "depth_grid.png"), np.vstack(rows))
    print(f"frames {frames}")
    print(f"wrote {out}/fit_grid.png, depth_grid.png  (colour: red 0 m -> blue 5 m)")


if __name__ == "__main__":
    main()
