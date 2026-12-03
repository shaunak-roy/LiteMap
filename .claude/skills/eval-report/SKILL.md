---
name: eval-report
description: Write an evaluation report for a MultiSG result (depth model comparison, calibration methods, perception or scene-graph quality) with reproducible numbers, the right baselines and honest limitations. Use when asked to evaluate, compare methods, summarize results, or produce numbers or tables for the ROB 535 report or a team update.
---

# Evaluation report

## Before writing

1. Every number must come from a command run in this session or from a cited experiment-log entry (`experiments/LOG.md`, E-number). No estimates, no numbers from memory.
2. Run the calibration-gate skill first if the result depends on depth or poses.
3. Measure on held-out data only: the 30% held-out anchor split from `multi_sg.depth.calibrate`, or tape-measured ground truth (`gt.csv`: `frame, u, v, true_Z_m`). Never report accuracy on the points used for fitting.

## Required content

1. **Question:** what is being compared and why.
2. **Setup:** run(s), frame count and subsampling, encoder/model (HF id), input size, device, commit, config values (flag provisional ones: camera pitch, lidar x/y).
3. **Baselines:** for depth, always include (i) raw network output, (ii) single median scale, and the method under test (e.g. inverse-depth affine fit `1/Z = a/Z_net + b`, lidar-only vs lidar + floor).
4. **Metrics, by range:** mean absolute error (m) and % error, broken down at least into < 1.5 m, floor, and overall. Include point/frame counts per bin.
5. **Table** with the numbers, then one or two sentences per row of what it means.
6. **Failure cases:** which frames or ranges did worst and a likely reason (turning frames, low camera height, far range ~11% error, odom drift).
7. **Limitations / threats:** single room, single run, provisional mounting values, ground truth size.
8. **Reproduce:** exact commands.

## Style

- Plain words; cite DovSG equations by number when talking about the method (e.g. Eq. 6 association score).
- Don't round away differences that matter, and don't claim significance from a handful of points.
- Write to `experiments/reports/<YYYY-MM-DD>-<topic>.md` unless the user asks for another place, and add a pointer entry in the experiment log.
