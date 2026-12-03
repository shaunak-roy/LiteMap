---
name: 535-550-separation
description: Keep ROB 535 project work (MultiSG) separate from ROB 550 course material. The MBots and their software stack come from ROB 550; MultiSG must not absorb ROB 550 assignment code or solutions, and must attribute what it builds on. Use when adding code for occupancy grids, SLAM, mapping, odometry, motion control or MBot bringup, when copying code from another folder or repo, and when writing the report.
---

# ROB 535 / ROB 550 separation

MultiSG is the ROB 535 (Self-Driving Cars, Fall 2026) project. The robots are ROB 550 MBots (Raspberry Pi, ROS 2 Jazzy, RPLidar, Pi camera). The boundary:

| Belongs to ROB 550 / the MBot platform (use, don't copy in) | Belongs to MultiSG (ROB 535) |
|---|---|
| MBot firmware, `mbot_bringup`, microROS agent, `camera_ros` setup | recording format (`record_room.py`), loaders (`data.py`) |
| ROB 550 lab/assignment code and solutions (SLAM, particle filter, occupancy mapping, controllers) | depth pipeline, calibration, perception bridge, scene graph, map sharing |
| ROB 550 handouts, datasets, starter code | our own occupancy grid / map merge, written for this project |

## Rules

1. **No ROB 550 assignment code in this repo**, even if a team member wrote it for 550. If the project needs the same capability (e.g. log-odds occupancy grid, Bresenham ray casting, map merging), write it fresh for MultiSG or use a public, licensed library, and say which.
2. **Platform software is a dependency, not source.** Reference MBot packages by name and version in docs; do not vendor them into `src/`.
3. **Before copying code from another path or repo**, ask where it came from. If the answer is a ROB 550 course repo or assignment, stop and tell the user.
4. **Attribute.** DovSG is a pinned, unmodified submodule; Depth Anything V2 and other models are named with licenses. Anything built on ROB 550 infrastructure is described as such in the report.
5. **Report wording:** only claim as a ROB 535 contribution what was built for ROB 535.

If unsure which side something falls on, ask the user rather than guessing.
