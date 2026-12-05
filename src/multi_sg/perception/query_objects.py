"""Find scene-graph objects from a text query, by CLIP similarity (DovSG's grounding).

Each object built by scene_graph.py carries DovSG's fused CLIP image feature (`clip_ft`). A
query is encoded with the same CLIP model (ViT-H-14), and objects are ranked by cosine
similarity. This is the CLIP-retrieval side of the proposal's experiment E0.

Writes <scene graph dir>/queries.csv (query, rank, object, class, similarity, x, y, z).

Run in .venv-dovsg, by file path:
  python3 src/multi_sg/perception/query_objects.py outputs/room_run1_scene_graph "black tool cabinet" "office chair" "laptop"
"""
import argparse
import csv
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multi_sg.paths import DOVSG_ROOT  # noqa: E402

sys.path.insert(0, str(DOVSG_ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene_graph_dir", help="--out folder of scene_graph.py")
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sg = Path(a.scene_graph_dir).resolve()

    with open(sg / "memory" / "instance_objects.pkl", "rb") as f:
        objects = pickle.load(f)
    with open(sg / "objects.csv") as fh:
        pos = {r["id"]: r for r in csv.DictReader(fh)}
    feats = np.stack([np.asarray(o["clip_ft"], np.float32).reshape(-1) for o in objects])
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)

    os.chdir(DOVSG_ROOT)                     # DovSG's checkpoint paths are relative to its root
    from dovsg.perception.models.myclip import MyClip
    clip = MyClip(device=a.device)
    with torch.no_grad():
        q = clip.get_text_feature(a.queries).float().cpu().numpy()

    rows = []
    for qi, query in enumerate(a.queries):
        sim = feats @ q[qi]
        print(f"\n{query!r}")
        for rank, k in enumerate(np.argsort(-sim)[:a.top], 1):
            oid = objects[k]["class_id"]
            p = pos.get(oid, {})
            print(f"  {rank}. {oid:<22} sim {sim[k]:.3f}  at ({p.get('x')}, {p.get('y')}, {p.get('z')}) m")
            rows.append(dict(query=query, rank=rank, object=oid, cls=objects[k]["class_name"],
                             similarity=round(float(sim[k]), 4), x=p.get("x"), y=p.get("y"), z=p.get("z")))
    with open(sg / "queries.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {sg / 'queries.csv'}")


if __name__ == "__main__":
    main()
