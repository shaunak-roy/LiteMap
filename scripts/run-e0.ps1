<#
.SYNOPSIS
  E0 in one go: DovSG scene graph -> score against the hand-made ground truth -> figures.

.DESCRIPTION
  Requirements (nothing else):
    - data: a DovSG export (multi_sg.cloud.fuse --dovsg) and the fused cloud (cloud_tsdf/cloud.ply)
    - a GPU with about 16 GB (RAM runs on the GPU), and both environments set up:
      .venv (uv sync) and .venv-dovsg (scripts\setup-dovsg-caen.ps1)
  The defaults are room_run1, so with that data in outputs\ this reproduces our numbers:
  91% of DovSG's objects are real, 38% get the right name, 0 of 20 "bins" are bins.
  The scene graph step is skipped if <Out>\scene_graph\objects.csv already exists (use -Force).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run-e0.ps1
#>
param(
    [string]$Export = "outputs\room_run1_dovsg",
    [string]$Cloud  = "outputs\room_run1_vitl\cloud_tsdf\cloud.ply",
    [string]$Gt     = "data\room_run1_objects_gt.csv",
    [string]$Out    = "outputs\room_run1_e0",
    [switch]$Force
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
foreach ($p in @($Export, $Cloud, $Gt, ".venv\Scripts\python.exe", ".venv-dovsg\Scripts\python.exe")) {
    if (-not (Test-Path $p)) { throw "missing: $p (see README, 'E0: ground truth vs DovSG')" }
}
$sg = Join-Path $Out "scene_graph"
$fig = Join-Path $Out "figures"
New-Item -ItemType Directory -Force $fig | Out-Null

function Invoke-Step($name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE)" }
}

if ($Force -or -not (Test-Path (Join-Path $sg "objects.csv"))) {
    Invoke-Step "1/3 DovSG scene graph (merge off; about 40 min, cached per frame)" {
        .\.venv-dovsg\Scripts\python.exe src\multi_sg\perception\scene_graph.py --export $Export --out $sg --ram-device cuda --merge-overlap 0
    }
} else { Write-Host "1/3 scene graph: $sg\objects.csv exists, skipped (-Force to rerun)" }

$env:PYTHONPATH = "src"
Invoke-Step "2/3 score against the ground truth" {
    .\.venv\Scripts\python.exe -m multi_sg.tools.score_objects --gt $Gt --pred $sg --out (Join-Path $Out "score")
}
Invoke-Step "3/3 figures" {
    .\.venv\Scripts\python.exe -m multi_sg.tools.gt_figure --gt $Gt --cloud $Cloud --out (Join-Path $fig "E0_gt_vs_dovsg_on_cloud_stats.png") --stats
    .\.venv\Scripts\python.exe -m multi_sg.tools.gt_figure --gt $Gt --cloud $Cloud --out (Join-Path $fig "E0_gt_vs_dovsg_on_cloud.png")
    .\.venv\Scripts\python.exe -m multi_sg.tools.gt_figure --gt $Gt --cloud $Cloud --out (Join-Path $fig "E0_gt_vs_dovsg_on_cloud_poster_highlights.png") --stats --label-size 26 --highlight "p_1,p_48,p_49,p_50,p_72,p_71,p_75,p_76,p_34,p_6,p_66"
}
Write-Host "`nDone. Scores: $Out\score\scores.json   Figures: $fig" -ForegroundColor Green
