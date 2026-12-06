#!/usr/bin/env bash
# E0 in one go: DovSG scene graph -> score against the hand-made ground truth -> figures.
# Requirements: a DovSG export + fused cloud (see README, "E0: ground truth vs DovSG"),
# a ~16 GB GPU, and .venv + .venv-dovsg set up. Defaults are room_run1; expected result:
# 91% of DovSG's objects are real, 38% get the right name, 0 of 20 "bins" are bins.
# usage: scripts/run-e0.sh [EXPORT] [CLOUD] [GT] [OUT]     (FORCE=1 reruns the scene graph)
set -euo pipefail
cd "$(dirname "$0")/.."
EXPORT=${1:-outputs/room_run1_dovsg}
CLOUD=${2:-outputs/room_run1_vitl/cloud_tsdf/cloud.ply}
GT=${3:-data/room_run1_objects_gt.csv}
OUT=${4:-outputs/room_run1_e0}
for p in "$EXPORT" "$CLOUD" "$GT" .venv/bin/python .venv-dovsg/bin/python; do
  [ -e "$p" ] || { echo "missing: $p (see README, 'E0: ground truth vs DovSG')"; exit 1; }
done
SG=$OUT/scene_graph; FIG=$OUT/figures; mkdir -p "$FIG"

if [ "${FORCE:-0}" = 1 ] || [ ! -f "$SG/objects.csv" ]; then
  echo "=== 1/3 DovSG scene graph (merge off) ==="
  .venv-dovsg/bin/python src/multi_sg/perception/scene_graph.py --export "$EXPORT" --out "$SG" --ram-device cuda --merge-overlap 0
else
  echo "1/3 scene graph: $SG/objects.csv exists, skipped (FORCE=1 to rerun)"
fi

export PYTHONPATH=src
echo "=== 2/3 score against the ground truth ==="
.venv/bin/python -m multi_sg.tools.score_objects --gt "$GT" --pred "$SG" --out "$OUT/score"
echo "=== 3/3 figures ==="
.venv/bin/python -m multi_sg.tools.gt_figure --gt "$GT" --cloud "$CLOUD" --out "$FIG/E0_gt_vs_dovsg_on_cloud_stats.png" --stats
.venv/bin/python -m multi_sg.tools.gt_figure --gt "$GT" --cloud "$CLOUD" --out "$FIG/E0_gt_vs_dovsg_on_cloud.png"
.venv/bin/python -m multi_sg.tools.gt_figure --gt "$GT" --cloud "$CLOUD" --out "$FIG/E0_gt_vs_dovsg_on_cloud_poster_highlights.png" \
  --stats --label-size 26 --highlight "p_1,p_48,p_49,p_50,p_72,p_71,p_75,p_76,p_34,p_6,p_66"
echo "Done. Scores: $OUT/score/scores.json   Figures: $FIG"
