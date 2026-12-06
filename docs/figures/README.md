# Report / poster figures (E0: ground truth vs DovSG)

| File | What it shows | Use |
|---|---|---|
| `E0_gt_vs_dovsg_on_cloud_stats.png` | room_run1 fused cloud from above in its real camera colours. Left: hand-labelled ground truth (75 objects). Right: DovSG's 82 objects and the names it gave them. Banner: pipeline Camera > RAM > Grounding DINO > SAM 2 > CLIP > 3D object, and three numbers: 91% are real objects, 38% get the right name, 0 of 20 "bins" were bins | poster |
| `E0_gt_vs_dovsg_on_cloud_poster_highlights.png` | same as `_stats`, every dot kept, only 5-6 labels per panel in very large text: window->box, fake wall->bin x3, cart->monitor, bowling ball (not real), workbench->bunk bed, and right ones laptop, chair x2, chair | poster |
| `E0_gt_vs_dovsg_on_cloud_poster_highlights.svg` | the highlights figure with editable text (open in Inkscape, Illustrator or PowerPoint) | poster editing |
| `E0_gt_vs_dovsg_on_cloud.png` | the two panels with full captions, axes in metres and the detailed pipeline description | report |

Object names in DovSG come from RAM (image tags) + Grounding DINO (one box per tag);
SAM 2 masks + depth give the 3D points; CLIP features + 3D overlap merge the views of one
object (`instance_process.py:679`).

All of them come from `data/room_run1_objects_gt.csv` (the E0 review of the unmerged scene
graph) and `outputs/room_run1_vitl/cloud_tsdf/cloud.ply`. To regenerate them, together with
the scores, run `scripts/run-e0.ps1` (or `scripts/run-e0.sh`). Its output, written to
`outputs/room_run1_e0/figures/`, is byte-identical to these files. See the README section
"E0: ground truth vs DovSG".

## small_run1 (the maze), same method

| File | What it shows | Use |
|---|---|---|
| `small_run1_E0_gt_vs_dovsg_on_cloud_poster_highlights.png` | small_run1 E0: hand review of all 138 DovSG detections (`data/small_run1_objects_gt.csv`) on the 1.0 m-cut fused cloud; 84% real objects, 36% right name, 0 of 37 "bins" were bins | poster |
| `small_run1_E0_gt_vs_dovsg_on_cloud_poster_highlights_with_photo.png` | the same two maps plus a photo of the real maze, header across all three columns | poster |

Regenerate with `scripts/run-e0-small.sh` (outputs in `outputs/small_run1_e0/` and `outputs/small_run1_E0_poster_with_photos.png`).
The full poster: `python3 poster/build_poster_final.py` -> `poster/final/poster_final.pdf`.
