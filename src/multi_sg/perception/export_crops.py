"""Save, for each scene-graph object, the photos it was detected in with its mask outlined.

Used by the ground-truth review page (multi_sg.tools.gt_labeler --pred ... --crops ...): the
reviewer sees exactly what DovSG called "bin" instead of guessing from the map.

Reads <memory>/instance_objects_raw.pkl (scene_graph.py; one entry per object before dropping
and merging, with every detection's image name and mask) and keeps the objects listed in
<pred>/objects.csv. For each, the --per largest detections are drawn: photo cropped around the
box (with margin), mask outline in red. Writes <out>/<object id>_<k>.jpg.

Run in .venv-dovsg:
  python3 src/multi_sg/perception/export_crops.py --memory outputs/room_run1_scene_graph_merge/memory --pred outputs/room_run1_scene_graph_merge/nomerge --export outputs/room_run1_dovsg --out outputs/room_run1_gt_review/crops
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multi_sg.paths import DOVSG_ROOT  # noqa: E402

sys.path.insert(0, str(DOVSG_ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(Path(a.pred) / "objects.csv", newline="") as fh:
        want = {r["id"] for r in csv.DictReader(fh)}
    with open(Path(a.memory) / "instance_objects_raw.pkl", "rb") as f:
        objects = pickle.load(f)
    n = 0
    for o in objects:
        if o["class_id"] not in want:
            continue
        areas = [int(np.asarray(m).sum()) for m in o["mask"]]
        order = np.argsort(areas)[::-1]
        picked, used = [], set()
        for k in order:                                  # largest masks, one per photo
            if o["image_name"][k] in used:
                continue
            used.add(o["image_name"][k])
            picked.append(k)
            if len(picked) >= a.per:
                break
        for j, k in enumerate(picked):
            img = cv2.imread(str(Path(a.export) / "rgb" / f"{o['image_name'][k]}.jpg"))
            m = np.asarray(o["mask"][k]).astype(np.uint8)
            if m.shape != img.shape[:2]:
                m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (0, 0, 255), 2)
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            mx, my = max(40, (x1 - x0) // 2), max(40, (y1 - y0) // 2)
            crop = img[max(0, y0 - my):min(img.shape[0], y1 + my), max(0, x0 - mx):min(img.shape[1], x1 + mx)]
            cv2.imwrite(str(out / f"{o['class_id']}_{j}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
            n += 1
    print(f"wrote {n} crops for {len(want)} objects to {out}")


if __name__ == "__main__":
    main()
