"""DovSG scene graph for an exported run (multi_sg.cloud.fuse --dovsg), on one GPU.

Runs DovSG's own memory pipeline, imported unchanged from third_party/DovSG, in the order
dovsg/controller.py does (get_view_dataset -> get_semantic_memory -> get_instances ->
get_instance_scene_graph). Controller itself is not used: it also imports the robot, ACE,
LightGlue and GPT task-planning code, none of which this needs.

    1. ViewDataset              our frames: rgb/, point/, mask/, poses/ (lidar-corrected poses)
    2. semantic memory          per frame: RAM tags -> Grounding DINO boxes -> SAM 2 masks ->
                                CLIP features (DovSG thresholds: box/text 0.2, NMS 0.5)
    3. InstanceProcess          detections merged across frames into 3D objects
                                (DovSG Eq. 6: 0.5 spatial + 0.4 visual + 0.1 text >= 0.75;
                                DBSCAN denoising; objects need >= 3 detections)
    4. SceneGraphProcesser      relations: each object "on" the floor or another object,
                                "inside", or "belong" (parts)

Two changes for an 8 GB GPU / no CUDA toolkit, neither touches DovSG's files:
  - RAM (tagging) runs on the CPU (--ram-device): the four models don't fit in 8 GB together.
  - Grounding DINO uses its pure-PyTorch deformable attention if its CUDA op isn't built.

Step 2 is cached per frame in <out>/memory/semantic_memory/, so a stopped run resumes.

Writes to --out:
    objects.csv          one row per object (after dropping --drop-classes): class, detections, points, centre, size, relation
    scene_graph.json     nodes and edges
    scene_graph.png      the graph from the floor: objects that support others drawn one by one,
                         the rest grouped per class (e.g. "chair x 8")
    objects_topdown.png  object points coloured and labelled over the whole cloud, from above
    objects.ply          the cloud: objects in colour, everything else grey
    objects_points.npz   each object's 3D points (m, world frame), keyed by object id
    memory/              DovSG's per-frame detections and annotated frames

Run in .venv-dovsg, by file path:
  python3 src/multi_sg/perception/scene_graph.py --export outputs/room_run1_dovsg --out outputs/room_run1_scene_graph
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multi_sg.paths import DOVSG_ROOT  # noqa: E402
from multi_sg.perception.fingerprint_image import use_pytorch_deform_attn_if_no_cuda_op  # noqa: E402

sys.path.insert(0, str(DOVSG_ROOT))

# objects in our lab room that Grounding DINO should always look for, on top of RAM's tags
# structure and parts, not objects: dropped after merging, as DovSG drops floor/wall/door
DROP_CLASSES = ["wheel", "tire", "ceiling", "pillar", "beam"]

ROOM_CLASSES = ["chair", "office chair", "table", "desk", "cabinet", "tool cabinet", "box",
                "storage bin", "trash can", "laptop", "monitor", "shelf", "cart"]


def box3d_overlap(b1, b2):
    """Exact intersection volume and IoU of 3D boxes (M,8,3) x (N,8,3), the one pytorch3d
    function DovSG uses (InstanceProcess.compute_3d_iou_accuracte_batch). pytorch3d needs a
    CUDA toolkit to build; this does the same with scipy: each box is a convex polyhedron
    (its hull's half-spaces), and their intersection is the polyhedron of both sets."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    b1, b2 = b1.detach().cpu().double().numpy(), b2.detach().cpu().double().numpy()

    def hulls(b):
        out = []
        for c in b:
            try:
                h = ConvexHull(c)
                out.append((h.equations, h.volume, c.min(0), c.max(0)))
            except Exception:                       # flat box: no volume, no overlap
                out.append(None)
        return out
    H1, H2 = hulls(b1), hulls(b2)
    inter = np.zeros((len(b1), len(b2)))
    iou = np.zeros((len(b1), len(b2)))
    for i, h1 in enumerate(H1):
        for j, h2 in enumerate(H2):
            if h1 is None or h2 is None or np.any(h1[3] < h2[2]) or np.any(h2[3] < h1[2]):
                continue
            hs = np.vstack([h1[0], h2[0]])          # rows: n.x + d <= 0
            # interior point: centre of the largest ball inside both (Chebyshev centre)
            norm = np.linalg.norm(hs[:, :3], axis=1, keepdims=True)
            res = linprog(np.r_[0, 0, 0, -1], A_ub=np.hstack([hs[:, :3], norm]), b_ub=-hs[:, 3],
                          bounds=[(None, None)] * 3 + [(0, None)], method="highs")
            if not res.success or res.x[3] < 1e-6:
                continue
            try:
                v = ConvexHull(HalfspaceIntersection(hs, res.x[:3]).intersections).volume
            except Exception:
                continue
            inter[i, j] = v
            iou[i, j] = v / (h1[1] + h2[1] - v)
    return torch.from_numpy(inter).float(), torch.from_numpy(iou).float()


def install_pytorch3d_stand_in():
    import types
    if "pytorch3d" in sys.modules:
        return
    ops = types.ModuleType("pytorch3d.ops")
    ops.box3d_overlap = box3d_overlap
    pkg = types.ModuleType("pytorch3d")
    pkg.ops = ops
    sys.modules.update({"pytorch3d": pkg, "pytorch3d.ops": ops})


class RamOn:
    """Stands in for DovSG's tagging model: same generate_tag call, on another device."""

    def __init__(self, model, device):
        self.model, self.device = model.to(device), device

    def generate_tag(self, image):
        return self.model.generate_tag(image.to(self.device))


def semantic_memory_step(view_dataset, memory_dir, add_classes, device, ram_device):
    sem_dir, vis_dir = memory_dir / "semantic_memory", memory_dir / "visualization"
    sem_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(exist_ok=True)
    todo = [k for k, n in enumerate(view_dataset.names) if not (sem_dir / f"{n}.pkl").exists()]
    if not todo:
        print("semantic memory: all frames cached")
        return
    import os
    os.chdir(DOVSG_ROOT)                     # DovSG's checkpoint paths are relative to its root
    use_pytorch_deform_attn_if_no_cuda_op()
    from dovsg.memory.ram_groundingdino_sam2_clip_semantic_memory import RamGroundingDinoSAM2ClipDataset
    sm = RamGroundingDinoSAM2ClipDataset(box_threshold=0.2, text_threshold=0.2,
                                         nms_threshold=0.5, device=device)
    if ram_device != device:
        sm.tagging_model = RamOn(sm.tagging_model, ram_device)
    torch.cuda.empty_cache()
    sm.add_classes = list(add_classes)       # DovSG ships its own lab's list; use ours
    with torch.no_grad():
        for k in tqdm(todo, desc="semantic memory"):
            name = view_dataset.names[k]
            det_res, annotated, _ = sm.semantic_process(image=view_dataset.images[k])
            with open(sem_dir / f"{name}.pkl", "wb") as f:
                pickle.dump(det_res, f)
            cv2.imwrite(str(vis_dir / f"{name}.jpg"), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    del sm
    torch.cuda.empty_cache()


def write_ply(path, xyz, rgb):
    v = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                  ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v["x"], v["y"], v["z"] = xyz.T
    v["red"], v["green"], v["blue"] = rgb.T
    with open(path, "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\n"
                  f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        fh.write(v.tobytes())


def draw_outputs(out, view_dataset, objects, graph):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    bg_idx = np.array(list(view_dataset.indexes_colors_mapping_dict.keys()))
    bg = view_dataset.index_to_point(bg_idx)
    cmap = plt.get_cmap("tab20")
    rows, obj_pts, obj_rgb = [], [], []
    for k, obj in enumerate(objects):
        p = view_dataset.index_to_point(obj["indexes"])
        node = graph.object_nodes.get(obj["class_id"])
        parent = node.parent.node_id if node is not None and node.parent is not None else ""
        rel = node.parent_relation if node is not None else ""
        lo, hi = p.min(0), p.max(0)
        rows.append(dict(id=obj["class_id"], cls=obj["class_name"],
                         detections=int(obj["num_detections"]), points=len(p),
                         x=round(float(p[:, 0].mean()), 2), y=round(float(p[:, 1].mean()), 2),
                         z=round(float(p[:, 2].mean()), 2),
                         size_x=round(float(hi[0] - lo[0]), 2), size_y=round(float(hi[1] - lo[1]), 2),
                         size_z=round(float(hi[2] - lo[2]), 2), relation=rel, parent=parent))
        obj_pts.append(p)
        obj_rgb.append(np.tile((np.array(cmap(k % 20)[:3]) * 255).astype(np.uint8), (len(p), 1)))
    with open(out / "objects.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    nodes = [dict(id=n.node_id, cls=n.node_class, is_part=bool(n.is_part))
             for n in graph.object_nodes.values()]
    edges = [dict(child=n.node_id, parent=n.parent.node_id, relation=n.parent_relation)
             for n in graph.object_nodes.values() if n.parent is not None]
    (out / "scene_graph.json").write_text(json.dumps(dict(nodes=nodes, edges=edges), indent=2))

    # graph from the floor: supporting objects one by one, everything else grouped per class
    root = graph.root.node_id
    parents = {e["parent"] for e in edges if e["parent"] != root}
    cls_of = {n["id"]: n["cls"] for n in nodes}
    G = nx.DiGraph()
    groups = {}
    for e in edges:
        c, par = e["child"], e["parent"]
        if par == root and c not in parents:
            groups.setdefault(cls_of[c], []).append(c)
        else:
            G.add_edge(par, c, relation=e["relation"])
    for cls, ids in groups.items():
        G.add_edge(root, f"{cls} x {len(ids)}" if len(ids) > 1 else ids[0], relation="on")
    depth = nx.single_source_shortest_path_length(G, root)
    layers = {}
    for n, d in depth.items():
        layers.setdefault(d, []).append(n)
    pos = {n: ((i + 1) / (len(ns) + 1), -d) for d, ns in layers.items() for i, n in enumerate(sorted(ns))}
    widest = max(len(v) for v in layers.values())
    fig, ax = plt.subplots(figsize=(max(10, 1.25 * widest), 2.4 * len(layers)))
    nx.draw_networkx_edges(G, pos, ax=ax, arrows=False, edge_color="#999")
    nx.draw_networkx_edge_labels(G, pos, ax=ax, font_size=7, rotate=False,
                                 edge_labels={(u, v): d["relation"] for u, v, d in G.edges(data=True)
                                              if u != root})
    for n, (x, y) in pos.items():
        is_group = " x " in n
        ax.text(x, y, "floor" if n == root else n.replace(" x ", "\nx "), ha="center", va="center",
                fontsize=8, bbox=dict(boxstyle="round", ec="#555",
                                      fc="#ddd" if n == root else "#fff4d6" if is_group else "#e8f0fe"))
    ax.set_title(f"DovSG scene graph of room_run1: {len(objects)} objects. Objects that support others "
                 "are drawn singly (blue); the rest are grouped per class (yellow), all 'on' the floor",
                 fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "scene_graph.png", dpi=170)
    plt.close(fig)

    # objects from above over the whole cloud
    fig, ax = plt.subplots(figsize=(9, 11))
    keep = (bg[:, 2] > 0.05) & (bg[:, 2] < 1.6)
    ax.scatter(bg[keep, 0], bg[keep, 1], s=0.2, c="#cfcfcf", linewidths=0)
    for k, (p, r) in enumerate(zip(obj_pts, rows)):
        ax.scatter(p[:, 0], p[:, 1], s=0.6, color=cmap(k % 20), linewidths=0)
        ax.annotate(r["id"], (r["x"], r["y"]), fontsize=7, ha="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=cmap(k % 20), alpha=0.85))
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"DovSG objects on the room_run1 cloud (grey), seen from above: {len(objects)} objects")
    fig.tight_layout()
    fig.savefig(out / "objects_topdown.png", dpi=170)
    plt.close(fig)

    np.savez_compressed(out / "objects_points.npz",
                        **{r["id"]: pts.astype(np.float32) for r, pts in zip(rows, obj_pts)})
    write_ply(out / "objects.ply", np.vstack([bg] + obj_pts),
              np.vstack([np.full((len(bg), 3), 170, np.uint8)] + obj_rgb))
    return rows, edges


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="folder written by multi_sg.cloud.fuse --dovsg")
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=int, default=1, help="use every Nth exported frame")
    ap.add_argument("--resolution", type=float, default=0.02,
                    help="voxel size, m (DovSG uses 0.01 with sensor depth; ours is noisier)")
    ap.add_argument("--add-classes", nargs="*", default=ROOM_CLASSES)
    ap.add_argument("--drop-classes", nargs="*", default=DROP_CLASSES,
                    help="classes removed after merging (structure and parts)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ram-device", default="cpu",
                    help="device for RAM tagging: cpu fits an 8 GB GPU; use cuda on 16 GB (e.g. CAEN)")
    a = ap.parse_args()
    export, out = Path(a.export).resolve(), Path(a.out).resolve()
    memory_dir = out / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)

    from dovsg.memory.view_dataset import ViewDataset
    view_dataset = ViewDataset(export, interval=a.interval, resolution=a.resolution,
                               nb_neighbors=35, std_ratio=1.5)
    print(f"view dataset: {len(view_dataset.names)} frames")

    semantic_memory_step(view_dataset, memory_dir, a.add_classes, a.device, a.ram_device)

    try:
        import pytorch3d.ops  # noqa: F401
    except ImportError:
        install_pytorch3d_stand_in()
    from dovsg.memory.instances.instance_process import InstanceProcess
    objects, _ = InstanceProcess(downsample_voxel_size=a.resolution,
                                 part_level_classes=["handle"]).get_instances(
        memory_dir=memory_dir, view_dataset=view_dataset)
    from dovsg.memory.instances.instance_utils import MapObjectList
    kept = MapObjectList()
    for o in objects:
        if o["class_name"] not in a.drop_classes:
            kept.append(o)
    print(f"instances: {len(objects)} objects, {len(kept)} after dropping {a.drop_classes}")
    objects = kept
    with open(memory_dir / "instance_objects.pkl", "wb") as f:
        pickle.dump(objects, f)

    from dovsg.memory.scene_graph.scene_graph_processer import SceneGraphProcesser
    graph = SceneGraphProcesser(part_level_classes=["handle"], resolution=a.resolution
                                ).build_scene_graph(view_dataset=view_dataset, instance_objects=objects)
    with open(memory_dir / "instance_scene_graph.pkl", "wb") as f:
        pickle.dump(graph, f)

    rows, edges = draw_outputs(out, view_dataset, objects, graph)
    for r in rows:
        print(f"  {r['id']:<22} {r['detections']:>3} det  ({r['x']:+.2f}, {r['y']:+.2f}, {r['z']:.2f}) m  "
              f"{r['relation']} {r['parent']}")
    print(f"wrote {out}/objects.csv, scene_graph.json, scene_graph.png, objects_topdown.png, objects.ply")


if __name__ == "__main__":
    main()
