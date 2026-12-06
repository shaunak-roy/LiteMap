"""Remove the empty horizontal band between gt_figure's stat tiles and its map panels.

gt_figure.py sizes the poster layout for room_run1's tall map; a squarer room leaves a white band.
Keeps 40 px of margin on each side of the band. Edits the PNG in place.

  python3 poster/trim_gap.py outputs/small_run1_e0/figures/E0_gt_vs_dovsg_on_cloud_poster_highlights.png
"""
import sys

import cv2
import numpy as np

for p in sys.argv[1:]:
    im = cv2.imread(p)
    blank = (im > 245).all(2).all(1)
    runs, s = [], None
    for y, b in enumerate(blank):
        if b and s is None:
            s = y
        if not b and s is not None:
            runs.append((s, y))
            s = None
    s, e = max(runs, key=lambda r: r[1] - r[0])
    if e - s > 80:
        cv2.imwrite(p, np.vstack([im[:s + 40], im[e - 40:]]))
        print(f"{p}: removed {e - s - 80} px")
