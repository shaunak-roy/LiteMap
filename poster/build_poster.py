"""Build the ROB 535 poster from the results in outputs/, in two versions:
    poster.pdf           48 x 36 in, landscape
    poster_portrait.pdf  36 x 48 in, portrait
Same content in both. Every number is read from a result file, not typed. Figures are copied
into poster/figures/. The University of Michigan logo is poster/figures/um_logo.png (cut from
the version of the poster the team added it to); without it the header falls back to text.
Also writes the .html for each, and preview.png / preview_portrait.png, with headless Chrome.

  python3 poster/build_poster.py
"""
import csv
import html
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
P = ROOT / "poster"
FIG = P / "figures"

FIGURES = {
    "photo.jpg": OUT / "room_run1_dovsg/rgb/000060.jpg",
    "poses.png": OUT / "room_run1_slam/compare.png",
    "cloud_eval.png": OUT / "room_run1_vitl/eval/comparison.png",
    "cloud_tsdf.png": OUT / "room_run1_vitl/cloud_tsdf/topdown.png",
    "objects.png": OUT / "room_run1_scene_graph/objects_topdown.png",
    "det_a.jpg": OUT / "room_run1_scene_graph/memory/visualization/000090.jpg",
    "det_b.jpg": OUT / "room_run1_scene_graph/memory/visualization/000150.jpg",
}

# our judgement of which object classes count as a correct top-1 answer for each query
QUERY_OK = {"office chair": {"chair", "stool"}, "black tool cabinet": {"cabinet", "cart"},
            "laptop": {"laptop", "computer"}, "trash can": {"trash can", "bin"},
            "workbench": {"workbench", "table", "desk"}, "computer monitor": {"monitor", "computer"}}


def load():
    j = lambda p: json.loads((OUT / p).read_text())
    slam, ev = j("room_run1_slam/summary.json"), j("room_run1_vitl/eval/metrics.json")
    obj_ev = j("room_run1_scene_graph/eval/metrics.json")["objects"]
    graph = j("room_run1_scene_graph/scene_graph.json")
    with open(OUT / "room_run1_scene_graph/objects.csv") as fh:
        objects = list(csv.DictReader(fh))
    with open(OUT / "room_run1_scene_graph/queries.csv") as fh:
        queries = [r for r in csv.DictReader(fh) if r["rank"] == "1"]
    with open(ROOT / "work/data/room_run1/room_run1/frames.csv") as fh:
        frames = list(csv.DictReader(fh))
    return slam, ev, obj_ev, graph, objects, queries, frames


AUTHORS = "Siddhartha Kundu &middot; Arnav Yadavili &middot; Shaunak Roy &middot; Jihao Zheng"

LAYOUTS = {
    # name: (html/pdf stem, preview stem, width px, height px, page size, main grid css, extra css)
    "landscape": ("poster", "preview", 4608, 3456, "48in 36in",
                  'grid-template-columns:1fr 1fr 1fr 1fr; grid-template-rows:auto 1fr; '
                  'grid-template-areas:"intro poses objects graph" "built cloud cloud side";', ""),
    "portrait": ("poster_portrait", "preview_portrait", 3456, 4608, "36in 48in",
                 'grid-template-columns:1fr 1fr 1fr; grid-template-rows:auto auto 1fr; '
                 'grid-template-areas:"intro poses objects" "cloud cloud cloud" "built graph side";',
                 ".tsdf {{ display:none; }}"),   # frees the room the scene-graph column needs
}


def main():
    slam, ev, obj_ev, graph, objects, queries, frames = load()
    FIG.mkdir(parents=True, exist_ok=True)
    for name, src in FIGURES.items():
        shutil.copy(src, FIG / name)

    dur_min = (float(frames[-1]["t"]) - float(frames[0]["t"])) / 60
    cl = ev["clouds"]
    pct = lambda x: f"{100 * x:.0f}%"
    cm = lambda x: f"{100 * x:.1f} cm"
    rows = [("Wheel odometry", cl["odometry"]), ("Lidar-corrected poses", cl["lidar-refined"]),
            ("+ TSDF fusion", cl["lidar-refined+TSDF"])]
    cloud_table = "".join(
        f"<tr><td>{n}</td><td>{cm(m['median_error_m'])}</td><td>{pct(m['within_tol_frac'])}</td>"
        f"<td>{pct(m['within_15cm_frac'])}</td><td>{pct(m['completeness_frac'])}</td></tr>"
        for n, m in rows)

    classes = Counter(o["cls"] for o in objects)
    root = next(n["id"] for n in graph["nodes"] if n["cls"] == "floor")
    supports = defaultdict(list)
    for e in graph["edges"]:
        if e["parent"] != root:
            supports[e["parent"]].append(e["child"])
    n_rel = sum(len(v) for v in supports.values())
    chips = "".join(f'<span class="chip">{html.escape(c)} <b>&times;{k}</b></span>'
                    for c, k in classes.most_common())
    sup_rows = "".join(
        f"<li><b>{html.escape(p)}</b> &larr; on: {html.escape(', '.join(sorted(cs)))}</li>"
        for p, cs in sorted(supports.items(), key=lambda kv: -len(kv[1])))

    q_rows, q_ok = "", 0
    for q in queries:
        ok = q["cls"] in QUERY_OK.get(q["query"], set())
        q_ok += ok
        q_rows += (f"<tr><td>&ldquo;{html.escape(q['query'])}&rdquo;</td><td>{html.escape(q['object'])}</td>"
                   f"<td>{float(q['similarity']):.2f}</td><td class=\"{'ok' if ok else 'no'}\">"
                   f"{'&#10003;' if ok else '&#10007;'}</td></tr>")

    fc = slam["final_correction"]
    cr = slam["crispness_cells"]
    d = dict(
        frames=f"{len(frames):,}", dur=f"{dur_min:.1f}", drift_xy=f"{slam['max_correction_xy_m']:.2f}",
        drift_yaw=f"{abs(fc['yaw_deg']):.0f}", cells_o=f"{cr['odometry']:,}", cells_r=f"{cr['refined']:,}",
        cells_pct=f"{100 * (1 - cr['ratio']):.0f}", inserted=slam["inserted"],
        med_o=cm(cl["odometry"]["median_error_m"]), med_r=cm(cl["lidar-refined"]["median_error_m"]),
        med_t=cm(cl["lidar-refined+TSDF"]["median_error_m"]), cloud_table=cloud_table,
        n_obj=len(objects), n_cls=len(classes), n_rel=n_rel, chips=chips, sup_rows=sup_rows,
        reach=obj_ev["reach_lidar_plane"], conf=obj_ev["confirmed"],
        conf_pct=f"{100 * obj_ev['confirmed'] / obj_ev['reach_lidar_plane']:.0f}",
        q_rows=q_rows, q_ok=q_ok, q_n=len(queries),
    )
    d["authors"] = AUTHORS
    d["logo"] = ('<img class="logo" src="figures/um_logo.png" alt="University of Michigan">'
                 if (FIG / "um_logo.png").exists() else
                 '<div class="um"><div class="u">UNIVERSITY OF MICHIGAN</div></div>')
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    for name, (stem, prev, W, H, page, grid, extra) in LAYOUTS.items():
        page_html = P / f"{stem}.html"
        page_html.write_text(TEMPLATE.format(W=W, H=H, page=page, grid=grid, **d).replace("/*EXTRA*/", extra.replace("{{", "{").replace("}}", "}")))
        if not chrome:
            print(f"wrote {page_html}; no Chrome found: print it to PDF at {page}")
            continue
        url = page_html.as_uri()
        common = [chrome, "--headless", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=15000"]
        subprocess.run(common + ["--no-pdf-header-footer", f"--print-to-pdf={P / (stem + '.pdf')}", url],
                       check=True, capture_output=True)
        subprocess.run(common + [f"--window-size={W},{H}", f"--screenshot={P / (prev + '.png')}", url],
                       check=True, capture_output=True)
        print(f"{name}: wrote {P / (stem + '.pdf')} ({page}) and {P / (prev + '.png')}")


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Seen Through - ROB 535 poster</title>
<link href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>
@page {{ size: {page}; margin: 0; }}
:root {{ --blue:#00274C; --maize:#FFCB05; --ink:#1b1f24; --mute:#55606b; --rule:#d5dbe1; --pale:#f3f5f8; }}
* {{ box-sizing:border-box; }}
html, body {{ margin:0; width:{W}px; height:{H}px; }}
body {{ font-family:"Source Sans 3","DejaVu Sans",sans-serif; color:var(--ink); font-size:30px; line-height:1.34;
       background:#fff; display:flex; flex-direction:column; }}
header {{ background:var(--blue); color:#fff; display:grid; grid-template-columns:auto 1fr auto; gap:60px; align-items:center;
          padding:40px 80px 44px; border-bottom:22px solid var(--maize); }}
.um {{ line-height:1.05; }}
.um .u {{ font-weight:800; font-size:58px; letter-spacing:.06em; color:var(--maize); }}
.um .e {{ font-weight:600; font-size:50px; margin-top:12px; }}
.title {{ text-align:center; }}
.title h1 {{ margin:0; font-size:112px; line-height:1.02; font-weight:800; }}
.title .sub {{ font-size:52px; color:var(--maize); margin-top:14px; font-weight:600; }}
.title .auth {{ font-size:42px; margin-top:16px; }}
.course {{ text-align:right; font-size:42px; line-height:1.3; border-left:6px solid var(--maize); padding-left:50px; }}
.logo {{ height:300px; border:0; border-radius:0; width:auto; padding-right:60px; border-right:6px solid var(--maize); }}
.course b {{ color:var(--maize); font-size:50px; }}
.pipe {{ display:flex; align-items:stretch; gap:0; padding:34px 80px 10px; }}
.step {{ flex:1; border-radius:18px; padding:20px 24px; font-size:30px; line-height:1.25; display:flex; flex-direction:column; justify-content:center; }}
.step b {{ display:block; font-size:34px; margin-bottom:4px; }}
.arrow {{ width:64px; display:flex; align-items:center; justify-content:center; font-size:56px; color:var(--blue); }}
.ours {{ background:var(--maize); }} .dov {{ background:var(--blue); color:#fff; }} .ext {{ background:#e3e7ec; }}
.legend {{ padding:6px 80px 0; font-size:28px; color:var(--mute); }}
.legend span {{ display:inline-block; width:30px; height:22px; border-radius:5px; vertical-align:-3px; margin:0 8px 0 28px; }}
main {{ flex:1; display:grid; {grid} gap:30px 56px; padding:24px 80px 20px; min-height:0; }}
section {{ min-width:0; }}
h2 {{ font-size:50px; color:var(--blue); margin:0 0 16px; padding-bottom:8px; border-bottom:6px solid var(--maize); line-height:1.1; }}
h3 {{ font-size:36px; color:var(--blue); margin:26px 0 8px; }}
p {{ margin:0 0 14px; }}
ul {{ margin:0 0 14px; padding-left:36px; }} li {{ margin-bottom:6px; }}
img {{ width:100%; display:block; border:2px solid var(--rule); border-radius:8px; }}
.cap {{ font-size:26px; color:var(--mute); margin:8px 0 18px; line-height:1.3; }}
.big {{ display:flex; gap:24px; margin:14px 0 18px; }}
.big div {{ flex:1; background:var(--pale); border-left:12px solid var(--maize); padding:14px 18px; border-radius:8px; }}
.big b {{ display:block; font-size:62px; color:var(--blue); line-height:1; }}
.big span {{ font-size:26px; color:var(--mute); }}
table {{ border-collapse:collapse; width:100%; font-size:30px; margin:6px 0 14px; }}
th, td {{ padding:8px 14px; border-bottom:2px solid var(--rule); text-align:right; white-space:nowrap; }}
th:first-child, td:first-child {{ text-align:left; }}
th {{ color:var(--blue); border-bottom:4px solid var(--blue); }}
tr:last-child td {{ font-weight:700; }}
.ok {{ color:#1a7f37; font-weight:800; }} .no {{ color:#b42318; font-weight:800; }}
.qtable tr:last-child td {{ font-weight:400; }}
.chip {{ display:inline-block; background:#e8f0fe; border:2px solid #9db4d8; border-radius:30px; padding:4px 16px; margin:0 8px 10px 0; font-size:28px; }}
.floor {{ display:inline-block; background:var(--blue); color:#fff; border-radius:12px; padding:6px 22px; font-weight:700; margin-bottom:12px; }}
.sup {{ font-size:28px; padding-left:30px; }}
.two {{ display:grid; grid-template-columns:1fr 1fr; gap:24px; }}
.cloudwrap {{ display:grid; grid-template-columns:2.15fr 1fr; gap:40px; align-items:start; }}
.note {{ background:#fff8db; border:3px solid var(--maize); border-radius:12px; padding:18px 24px; font-size:29px; }}
.refs {{ font-size:23px; color:var(--mute); line-height:1.3; }}
.refs ol {{ padding-left:30px; margin:0; }}
footer {{ background:var(--blue); color:#fff; font-size:24px; line-height:1.35; padding:14px 80px; display:grid; grid-template-columns:1fr auto; gap:40px; }}
footer b {{ color:var(--maize); }}
/*EXTRA*/
</style></head><body>

<header>
  {logo}
  <div class="title">
    <h1>Seen Through: Open-Vocabulary Scene-Graph<br>Memory on a Low-Cost Robot</h1>
    <div class="sub">Rebuilding DovSG from a 2D lidar and one camera, with no depth sensor</div>
    <div class="auth">{authors}</div>
  </div>
  <div class="course"><b>ROB 535</b><br>Self-Driving Cars<br><b style="font-size:44px;color:#fff">Michigan Engineering</b><br>Fall 2026</div>
</header>

<div class="pipe">
  <div class="step ext"><b>MBot run</b>{frames} photos, 2D lidar scans, wheel odometry ({dur} min)</div><div class="arrow">&#10140;</div>
  <div class="step ext"><b>Monocular depth</b>Depth Anything V2, metric, ViT-L</div><div class="arrow">&#10140;</div>
  <div class="step ours"><b>Depth calibration</b>per frame, to lidar + floor anchors</div><div class="arrow">&#10140;</div>
  <div class="step ours"><b>Lidar scan matching</b>corrected camera poses</div><div class="arrow">&#10140;</div>
  <div class="step ours"><b>TSDF fusion + export</b>3D cloud; frames in DovSG format</div><div class="arrow">&#10140;</div>
  <div class="step dov"><b>DovSG perception</b>RAM &rarr; Grounding DINO &rarr; SAM 2 &rarr; CLIP</div><div class="arrow">&#10140;</div>
  <div class="step dov"><b>DovSG memory</b>merge across frames &rarr; 3D objects &rarr; scene graph</div>
</div>
<div class="legend"><span class="ours"></span>built for this project<span class="dov"></span>DovSG [1], unmodified<span class="ext"></span>robot data / off-the-shelf model</div>

<main>
<section style="grid-area:intro">
  <h2>Problem</h2>
  <p>Robots that share space with people need a memory that names things in open vocabulary and knows
  where they are. <b>DovSG</b> [1] builds such a memory, a 3D scene graph of objects and their relations,
  but it assumes an <b>RGB-D camera</b> and <b>DROID-SLAM poses</b>.</p>
  <p>Low-cost fleets have neither: our MBots have a 640&times;480 camera 7 cm above the floor, a 2D lidar and
  wheel odometry.</p>
  <div class="note"><b>RQ1 / E0:</b> Can DovSG's memory be rebuilt from a 2D lidar and one camera, and how
  accurate is it?</div>

  <h2 style="margin-top:34px">Platform and data</h2>
  <img src="figures/photo.jpg" alt="Camera view from the MBot" style="height:520px;object-fit:cover;object-position:50% 30%">
  <p class="cap">The robot's view: 7 cm above the floor, where depth networks trained on human-height images
  are least reliable.</p>
  <ul>
    <li>ROB 550 MBot: Raspberry Pi camera, RPLidar, ROS 2 Jazzy</li>
    <li><b>room_run1</b>: one teleoperated run through a lab, {frames} photos at 5 Hz over {dur} min, each paired
    with the nearest lidar scan and odometry pose</li>
    <li>Perception offline on one 8 GB laptop GPU</li>
  </ul>

</section>

<section style="grid-area:built">
  <h2>What we built</h2>
  <h3>Metric depth from one photo</h3>
  <p>Depth Anything V2 [2] gets shapes right but the scale wrong from this low viewpoint. Each frame is
  corrected by a monotone piecewise-linear fit in log depth, anchored on lidar returns projected into the
  image and on floor pixels of known depth.</p>
  <h3>Poses from the lidar, not the camera</h3>
  <p>Each scan is aligned to a distance field of all earlier scans (Gauss-Newton on x, y, yaw, with robust
  weights), with odometry only as the initial guess. This replaces DROID-SLAM, which needs sensor depth.</p>
  <h3>Fusion and handoff to DovSG</h3>
  <p>Edge filter, DovSG's per-frame outlier filter, then Open3D TSDF fusion [7]. Keyframes are exported
  in DovSG's input format with our poses, and DovSG's own pipeline builds the graph.</p>
  <h3>Evaluation without ground truth</h3>
  <p>The reference is the 2D lidar map at 18 cm height. Clouds and objects are cut at that height and
  scored by distance to the nearest lidar-measured surface.</p>
</section>

<section style="grid-area:poses">
  <h2>1 &middot; The lidar fixes the poses</h2>
  <img src="figures/poses.png" alt="Lidar scans with odometry poses vs corrected poses">
  <p class="cap">Every lidar scan drawn with wheel-odometry poses (left) and lidar-corrected poses (right).
  Red: lidar hits; blue: robot path; green: start.</p>
  <div class="big">
    <div><b>{drift_yaw}&deg;</b><span>heading drift removed (up to {drift_xy} m in position)</span></div>
    <div><b>&minus;{cells_pct}%</b><span>wall cells: {cells_o} &rarr; {cells_r}; walls become single lines</span></div>
  </div>
  <p>The corrected path closes on itself. Matching against the whole map, not only the last scan, pulls the
  pose back onto known walls whenever the robot returns.</p>
</section>

<section style="grid-area:objects">
  <h2>3 &middot; DovSG objects in 3D</h2>
  <img src="figures/objects.png" alt="Scene graph objects on the room cloud from above">
  <p class="cap">The {n_obj} objects, coloured and labelled on the room's cloud (grey), seen from above.</p>
  <div class="big">
    <div><b>{n_obj}</b><span>object instances, {n_cls} classes</span></div>
    <div><b>{conf}/{reach}</b><span>objects at lidar height confirmed by the lidar ({conf_pct}%)</span></div>
  </div>
</section>

<section style="grid-area:graph">
  <h2>4 &middot; The scene graph</h2>
  <div class="floor">floor</div>
  <div>{chips}</div>
  <h3>{n_rel} object-on-object relations</h3>
  <ul class="sup">{sup_rows}</ul>
  <p class="cap">Everything not listed is &ldquo;on&rdquo; the floor. Structure and part classes (wheel, tire,
  ceiling, pillar, beam) are dropped, as DovSG drops floor, wall and door.</p>
  <div class="two">
    <img src="figures/det_a.jpg" alt="Detections in frame 90"><img src="figures/det_b.jpg" alt="Detections in frame 150">
  </div>
  <p class="cap">DovSG perception on two frames: RAM tags, Grounding DINO boxes, SAM 2 masks.</p>
</section>

<section style="grid-area:cloud">
  <h2>2 &middot; Point cloud accuracy against the lidar map</h2>
  <div class="cloudwrap">
    <div>
      <img src="figures/cloud_eval.png" alt="Cloud slice error vs lidar reference">
      <p class="cap">Each cloud cut at lidar height (18 &plusmn; 5 cm). Grey: lidar walls. Points coloured by distance to the
      nearest wall: green &le; 5 cm, orange 5&ndash;15 cm, red &gt; 15 cm. Right: cumulative error.</p>
    </div>
    <div>
      <table>
        <tr><th>Cloud</th><th>Median</th><th>&le;5 cm</th><th>&le;15 cm</th><th>Walls</th></tr>
        {cloud_table}
      </table>
      <p>Median error falls from <b>{med_o}</b> to <b>{med_r}</b> with lidar poses, and to <b>{med_t}</b> with
      fusion. Fusion keeps only surfaces several frames agree on: more accurate, but fewer walls covered.</p>
      <div class="tsdf"><img src="figures/cloud_tsdf.png" alt="Fused cloud from above">
      <p class="cap">The fused cloud from above (left) and against the lidar (right, red).</p></div>
    </div>
  </div>
</section>

<section style="grid-area:side">
  <h2>5 &middot; Finding objects by text</h2>
  <table class="qtable">
    <tr><th>Query</th><th>Top-1 object</th><th>CLIP</th><th></th></tr>
    {q_rows}
  </table>
  <p class="cap">Objects ranked by CLIP similarity to the query, as DovSG grounds instructions. The top result is
  the right kind of object for {q_ok} of {q_n} queries.</p>

  <h2 style="margin-top:20px">Limitations and next steps</h2>
  <ul>
    <li><b>Over-split objects</b> and some wrong labels (noisy depth, low viewpoint). Next: merge
    same-class overlapping objects.</li>
    <li><b>No object ground truth yet.</b> Next: precision, recall and position error (E0).</li>
    <li>Checks use one height only; depth is calibrated on the same lidar.</li>
    <li>Then: share maps and graphs between two robots (E1).</li>
  </ul>
</section>
</main>

<footer><div><b>References.</b> [1] Yan et al., DovSG: Dynamic Open-Vocabulary 3D Scene Graphs for Long-Term Language-Guided Mobile Manipulation, IEEE RA-L 2025.
[2] Yang et al., Depth Anything V2, NeurIPS 2024. Grounding DINO (Liu et al., ECCV 2024); SAM 2 (Ravi et al., 2024); CLIP (Radford et al., ICML 2021), OpenCLIP ViT-H-14;
RAM (Zhang et al., 2023); [7] Open3D (Zhou et al., 2018). MBot platform from UM ROB 550. DovSG and all models are used unmodified.</div>
<div style="align-self:center">Code: github.com/shaunak-roy/MultiSG</div></footer>
</body></html>
"""

if __name__ == "__main__":
    main()
