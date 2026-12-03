---
name: experiment-log
description: Record every MultiSG experiment (depth model/encoder runs, calibration method comparisons, parameter sweeps, perception or scene-graph runs) in an append-only log so results stay reproducible. Use whenever an experiment is run, a metric is produced, or a team decision is made from results.
---

# Experiment log

Every result the team might cite in the ROB 535 report must be traceable to an exact command, commit and config. The log is `experiments/LOG.md` (plain text, committed). Outputs themselves stay in `outputs/` / `work/`, which are git-ignored.

## When to write an entry

- After running `multi_sg.depth.run_frames`, `multi_sg.depth.calibrate`, `scripts/setup-rgbd.sh`, a perception script, or any new evaluation.
- When a run fails or a result is negative. Negative results are entries too.
- When the team makes a decision from results (e.g. "Depth Anything V2 only", Nov 12).

## Entry format

Append (never rewrite old entries; add a correction entry instead):

```markdown
## E<NNN> — <YYYY-MM-DD> — <one-line question being answered>

- **Commit:** `<git rev-parse --short HEAD>` (+ "dirty" if `git status --porcelain` shows changes to tracked code)
- **Branch:** <branch>
- **Machine / device:** <laptop CPU | laptop CUDA | CAEN RTX ...>, from run.json `device`
- **Data:** run name (e.g. `room_run1`), frames used (`--every N`), count
- **Command(s):** exact, copy-pasteable
- **Config:** relevant values from `config/mbot_mount.yaml` (esp. camera `pitch_deg`, still provisional), encoder, input size, any overrides
- **Output folder:** `outputs/<run>_<encoder>/...`
- **Metrics:** numbers copied from the tool's output, with the split they were measured on (held-out 30%, gt.csv, ...)
- **Result:** what it shows, in one or two sentences
- **Next:** what this changes or what to try next
```

## Rules

- Copy metrics from actual output in this session. Never type a number from memory or estimate one.
- Number entries sequentially; read the last entry first to get the next number.
- If a result was produced on a dirty tree, say so; it may not be reproducible.
- Reference earlier entries by ID when comparing ("vs E004: floor error 1.2% → 0.9%").
- If `experiments/LOG.md` does not exist, create it with a one-line header, then the entry.
