# References (poster and report)

What each part of the pipeline is built on. "Core" = must be on the poster; "supporting" = add if
space allows (always in the report). Model versions are the ones the code actually loads.

## Core

1. **DovSG** (scene graph: memory, association, relations; the base of the project)
   Z. Yan, S. Li, Z. Wang, L. Wu, H. Wang, J. Zhu, L. Chen, J. Liu, "Dynamic Open-Vocabulary 3D
   Scene Graphs for Long-Term Language-Guided Mobile Manipulation," *IEEE Robotics and Automation
   Letters*, vol. 10, no. 5, pp. 4252–4259, 2025. doi:10.1109/LRA.2025.3547643. arXiv:2410.11989.
   Used: `third_party/DovSG`, run by `perception/scene_graph.py`.

2. **Depth Anything V2** (monocular depth; metric Hypersim model, ViT-L)
   L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, H. Zhao, "Depth Anything V2," *NeurIPS*,
   2024. arXiv:2406.09414.
   Used: `depth/run_frames.py`, `depth/metric_depth.py`.

3. **Grounding DINO** (open-vocabulary boxes; Swin-T OGC, inside DovSG)
   S. Liu, Z. Zeng, T. Ren, F. Li, H. Zhang, J. Yang, C. Li, J. Yang, H. Su, J. Zhu, L. Zhang,
   "Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection,"
   *ECCV*, 2024. arXiv:2303.05499.

4. **SAM 2** (masks from boxes; Hiera-L, inside DovSG)
   N. Ravi, V. Gabeur, Y.-T. Hu, R. Hu, C. Ryali, T. Ma, H. Khedr, R. Rädle, C. Rolland, L. Gustafson,
   E. Mintun, J. Pan, K. V. Alwala, N. Carion, C.-Y. Wu, R. Girshick, P. Dollár, C. Feichtenhofer,
   "SAM 2: Segment Anything in Images and Videos," *ICLR*, 2025. arXiv:2408.00714.

5. **CLIP** (image/text features; OpenCLIP ViT-H-14 trained on LAION-2B, inside DovSG; also our
   label matching in `perception/score_gt.py` and queries in `query_objects.py`)
   A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision,"
   *ICML*, 2021. arXiv:2103.00020.
   M. Cherti et al., "Reproducible Scaling Laws for Contrastive Language-Image Learning," *CVPR*,
   2023 (OpenCLIP / LAION-2B weights). arXiv:2212.07143.

6. **Recognize Anything (RAM)** (image tags that become the detector's class list; RAM Swin-L 14M,
   inside DovSG)
   Y. Zhang et al., "Recognize Anything: A Strong Image Tagging Model," *CVPR Workshops*, 2024.
   arXiv:2306.03514.

7. **Open3D** (TSDF fusion, statistical outlier filter, PLY/mesh I/O)
   Q.-Y. Zhou, J. Park, V. Koltun, "Open3D: A Modern Library for 3D Data Processing,"
   arXiv:1801.09847, 2018.
   Used: `cloud/fuse.py`.

8. **TSDF fusion** (the method Open3D's volume implements)
   B. Curless, M. Levoy, "A Volumetric Method for Building Complex Models from Range Images,"
   *SIGGRAPH*, 1996.

9. **Lidar scan-to-map matching** (`slam/scan_match.py` is our own code; the method follows these)
   S. Kohlbrecher, O. von Stryk, J. Meyer, U. Klingauf, "A Flexible and Scalable SLAM System with
   Full 3D Motion Estimation," *IEEE SSRR*, 2011 (Hector SLAM: Gauss-Newton scan-to-map
   alignment on a grid map, no loop closure).
   S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*, MIT Press, 2005 (likelihood field:
   matching scans against a distance-to-nearest-wall map).

## Supporting

10. **HOV-SG** (CLIP feature = 0.75 masked crop + 0.25 full crop, which DovSG credits to it)
    A. Werby, C. Huang, M. Büchner, A. Valada, W. Burgard, "Hierarchical Open-Vocabulary 3D Scene
    Graphs for Language-Grounded Robot Navigation," *RSS*, 2024.

11. **ConceptGraphs** (the open-vocabulary 3D scene-graph line DovSG's object association builds on)
    Q. Gu et al., "ConceptGraphs: Open-Vocabulary 3D Scene Graphs for Perception and Planning,"
    *ICRA*, 2024. arXiv:2309.16650.

12. **Camera calibration** (checkerboard intrinsics, `camera/calibrate_intrinsics.py`, via OpenCV)
    Z. Zhang, "A Flexible New Technique for Camera Calibration," *IEEE TPAMI*, 22(11), 2000.
    G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, 2000.

### Depth: what Depth Anything V2 is built on, and the standard tools inside our calibration

13. **Hypersim** (the synthetic indoor dataset the metric Depth Anything V2 model we use was
    fine-tuned on; the reason its scale is wrong for a 7 cm-high camera)
    M. Roberts et al., "Hypersim: A Photorealistic Synthetic Dataset for Holistic Indoor Scene
    Understanding," *ICCV*, 2021. arXiv:2011.02523.

14. **DINOv2 + DPT** (Depth Anything V2's encoder and depth head; cite only if the poster explains
    the model's architecture)
    M. Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision," *TMLR*, 2024.
    arXiv:2304.07193.
    R. Ranftl, A. Bochkovskiy, V. Koltun, "Vision Transformers for Dense Prediction," *ICCV*, 2021.

15. **Scale-and-shift alignment in inverse depth (MiDaS)** (the idea behind our calibration's
    baseline fit 1/Z = a/Z_net + b; our final per-frame fit, piecewise-linear in log depth with
    lidar + floor anchors, is our own extension)
    R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, V. Koltun, "Towards Robust Monocular Depth
    Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer," *IEEE TPAMI*, 44(3), 2022.

16. **RANSAC** (robust fitting of each frame's calibration, ignoring bad anchors)
    M. A. Fischler, R. C. Bolles, "Random Sample Consensus: A Paradigm for Model Fitting with
    Applications to Image Analysis and Automated Cartography," *Comm. ACM*, 24(6), 1981.

17. **Huber loss** (down-weighting outliers in the calibration fit and in the scan matcher)
    P. J. Huber, "Robust Estimation of a Location Parameter," *Annals of Mathematical
    Statistics*, 35(1), 1964.

## Acknowledge, not cite
- MBot platform and its ROS 2 bringup / wheel odometry: University of Michigan ROB 550 (the robot
  and its stack are course hardware; MultiSG contains none of its code).
- Hardware: Slamtec RPLidar (2D lidar), Raspberry Pi camera.

## Ours (no citation)
Per-frame depth calibration against lidar + floor anchors (`depth/calibrate.py`), the
lidar-camera mounting and time alignment (`data.py`), the scan matcher implementation, the DovSG
export from our own poses and depth (`cloud/fuse.py`), cloud and object evaluation against the
lidar map (`cloud/evaluate.py`), ground-truth scoring (`perception/score_gt.py`).
