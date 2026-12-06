#!/usr/bin/env bash
# E0 for small_run1 (the maze), same tools as run-e0.sh: score + figures from the hand review
# data/small_run1_objects_gt.csv of the no-cut scene graph (outputs/small_run1_scene_graph_nocut).
# Background cloud = the 1.0 m-cut TSDF (clean maze walls; object positions do not depend on it).
# usage: scripts/run-e0-small.sh
set -euo pipefail
cd "$(dirname "$0")/.."
GT=data/small_run1_objects_gt.csv
SG=outputs/small_run1_scene_graph_nocut
CLOUD=outputs/small_run1_vitl/cloud_tsdf_max1m/cloud.ply
OUT=outputs/small_run1_e0; FIG=$OUT/figures; mkdir -p "$FIG"
export PYTHONPATH=src
.venv/bin/python -m litemap.tools.score_objects --gt "$GT" --pred "$SG" --out "$OUT/score"
.venv/bin/python -m litemap.tools.gt_figure --gt "$GT" --cloud "$CLOUD" --out "$FIG/E0_gt_vs_dovsg_on_cloud.png"
.venv/bin/python -m litemap.tools.gt_figure --gt "$GT" --cloud "$CLOUD" --out "$FIG/E0_gt_vs_dovsg_on_cloud_stats.png" --stats --fit-inside
.venv/bin/python -m litemap.tools.gt_figure --gt "$GT" --cloud "$CLOUD" --out "$FIG/E0_gt_vs_dovsg_on_cloud_poster_highlights.png" \
  --stats --label-size 22 --group 0.4 --fit-inside --highlight "p_2,p_10,p_23,p_27,p_123,p_126,p_136,p_139"
.venv/bin/python poster/trim_gap.py "$FIG/E0_gt_vs_dovsg_on_cloud_stats.png" "$FIG/E0_gt_vs_dovsg_on_cloud_poster_highlights.png"
cp "$FIG/E0_gt_vs_dovsg_on_cloud_poster_highlights.png" outputs/small_run1_E0_poster_highlights.png
.venv/bin/python poster/e0_with_photos.py --gt "$GT" --maps "$FIG/E0_gt_vs_dovsg_on_cloud_poster_highlights.png" \
  --photos outputs/small_run1_setup/setup_overview.png --photo-title "The real maze (photo)" --out outputs/small_run1_E0_poster_with_photos.png
echo "Figures: $FIG   (poster copy: outputs/small_run1_E0_poster_highlights.png)"
