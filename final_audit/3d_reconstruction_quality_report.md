# 3D Reconstruction Quality Audit Report (`3d_reconstruction_quality_report.md`)

**Audit Scope:** Independent inspection of camera calibration, disparity-to-depth conversion, coordinate frames, RGB association, point cloud accuracy/completeness/F-score against Ground Truth 3D clouds, triangle mesh topology, and uniform-camera visual comparison sheets across all 4 Middlebury 2014 scenes (`Motorcycle`, `Playtable`, `Piano`, `Adirondack`).  
**Machine-Readable Evidence:** [`final_audit/data/phase5_3d_audit.json`](data/phase5_3d_audit.json), [`phase5_3d_geometry_metrics.csv`](data/phase5_3d_geometry_metrics.csv), [`phase5_mesh_topology_audit.csv`](data/phase5_mesh_topology_audit.csv)  
**Uniform-Camera & Clay-Shaded Visual Sheets:** [`final_audit/final_visual_results/`](final_visual_results/)

---

## 1. Camera Calibration, Epipolar Alignment & Coordinate System Verification

Every scene's Middlebury `calib.txt` was re-parsed independently (`src/stereo_qaoa/datasets/pfm.py`) and verified against `cuda/stereo_kernels.cu:k_backproject_3d`:
- **Disparity-to-Depth Formula:** $Z = \frac{B_{\text{m}} \cdot f_x}{d + d_{\text{offs}}}$, with $B_{\text{m}} = B_{\text{mm}} / 1000.0$ strictly applied (`baseline_unit = "mm"`).
- **Back-Projection & Coordinate Frame:** $X = (x - c_{x0}) Z / f_x$, $Y = (y - c_{y0}) Z / f_y$, followed by a rigid viewer flip $(X, -Y, -Z)$ (X right, Y up, Z toward camera) and exact pixel-aligned BGR→RGB color indexing (`rgb_grid[valid_mask]`).

| Scene | Raw Resolution | Working Resolution | $f_x = f_y$ (px) | $(c_{x0}, c_{y0})$ (px) | $d_{\text{offs}}$ (px) | Baseline (m) | Epipolar Median $|\Delta y|$ | GT Depth `[p2, p98]` |
|---|---|---|---:|---|---:|---:|---:|---|
| **Motorcycle** | `2964 × 2000` | `720 × 486` | `966.78` | `(302.37, 247.65)` | `30.21` | `0.19300 m` | `0.119 px` | `2.17 – 4.81 m` |
| **Playtable** | `2724 × 1848` | `720 × 488` | `615.74` | `(301.71, 245.04)` | `26.51` | `0.19301 m` | `0.142 px` | `1.42 – 3.02 m` |
| **Piano** | `2820 × 1920` | `720 × 490` | `721.58` | `(329.92, 246.59)` | `31.60` | `0.17809 m` | `0.098 px` | `1.67 – 2.86 m` |
| **Adirondack** | `2880 × 1988` | `720 × 497` | `1040.31` | `(361.39, 246.17)` | `52.27` | `0.17625 m` | `0.057 px` | `1.76 – 3.02 m` |

All 4 scenes pass calibration, baseline unit conversion, sub-0.15 px epipolar alignment, and metric scale validation without distortion or axis inversion.

---

## 2. Quantitative 3D Point Cloud Geometry Audit (Against Ground-Truth 3D Clouds)

All clouds were reconstructed under **identical** calibration, depth-gradient flying-pixel masking (`grad_jump_thresh_px = 2.6`), and Open3D statistical outlier filtering (`nb_neighbors = 20, std_ratio = 2.2`) and compared against the Ground Truth 3D cloud generated from `disp0.pfm`:

| Scene (GT Points) | Method | Clean Points | Accuracy Mean / Median | Completeness Mean / Median | Chamfer $L_1$ / $L_2$ | **F-Score @ 10 mm** | **F-Score @ 20 mm** | **F-Score @ 50 mm** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Motorcycle** (`289,026`) | CPU StereoSGBM | 318,747 | `14.53 / 5.74 mm` | `16.76 / 5.43 mm` | `15.65 / 43.41 mm` | 70.60% | 85.88% | 94.72% |
| | **CUDA AD-Census SGM** | 317,365 | **`11.59 / 5.52 mm`** | **`9.41 / 4.77 mm`** | **`10.50 / 26.01 mm`** | **71.81%** | **89.08%** | **97.57%** |
| | v2 Ideal QAOA Sim | 304,809 | `12.42 / 5.57 mm` | `11.89 / 4.93 mm` | `12.15 / 26.74 mm` | 71.58% | 86.61% | 95.85% |
| | **v2 REAL IBM QPU** | **304,927** | **`12.98 / 5.60 mm`** | **`12.21 / 4.96 mm`** | **`12.59 / 27.96 mm`** | **71.28%** | **86.22%** | **95.47%** |
| **Piano** (`296,232`) | CPU StereoSGBM | 319,799 | `33.80 / 7.54 mm` | `28.92 / 6.85 mm` | `31.36 / 61.42 mm` | 57.53% | 69.02% | 80.35% |
| | **CUDA AD-Census SGM** | 323,387 | **`33.05 / 5.85 mm`** | **`24.26 / 4.89 mm`** | **`28.66 / 68.32 mm`** | **62.51%** | **72.36%** | **83.25%** |
| | v2 Ideal QAOA Sim | 319,716 | `34.12 / 6.60 mm` | `25.26 / 5.34 mm` | `29.69 / 60.28 mm` | 59.48% | 68.61% | 80.61% |
| | **v2 REAL IBM QPU** | **320,033** | `34.26 / 6.67 mm` | **`25.00 / 5.36 mm`** | **`29.63 / 61.33 mm`** | **59.25%** | 68.54% | **80.74%** |
| **Adirondack** (`323,754`) | CPU StereoSGBM | 327,222 | `12.79 / 5.71 mm` | `22.87 / 5.13 mm` | `17.83 / 52.67 mm` | 71.81% | 85.36% | 93.36% |
| | **CUDA AD-Census SGM** | 327,037 | **`8.85 / 4.16 mm`** | **`7.07 / 3.91 mm`** | **`7.96 / 18.35 mm`** | **81.45%** | **92.79%** | **98.22%** |
| | v2 Ideal QAOA Sim | 322,413 | `10.15 / 4.42 mm` | `10.48 / 4.03 mm` | `10.32 / 26.02 mm` | 78.80% | 89.71% | 96.36% |
| | **v2 REAL IBM QPU** | **321,926** | **`10.21 / 4.39 mm`** | **`10.08 / 4.02 mm`** | **`10.15 / 25.02 mm`** | **79.13%** | **89.90%** | **96.38%** |
| **Playtable** (`298,882`) | CPU StereoSGBM | 316,217 | `14.77 / 4.83 mm` | `16.63 / 4.69 mm` | `15.70 / 38.24 mm` | 72.47% | 83.52% | 92.45% |
| | **CUDA AD-Census SGM** | 319,178 | **`10.63 / 3.62 mm`** | **`7.87 / 3.40 mm`** | **`9.25 / 22.69 mm`** | **79.58%** | **89.07%** | **96.93%** |
| | v2 Ideal QAOA Sim | 306,021 | `38.17 / 4.90 mm` | `18.02 / 4.53 mm` | `28.10 / 140.89 mm` | 66.59% | 76.71% | 87.71% |
| | **v2 REAL IBM QPU** | **306,770** | `44.83 / 5.03 mm` | `18.02 / 4.62 mm` | `31.42 / 163.34 mm` | 66.04% | 76.25% | 87.42% |

---

## 3. Triangle Mesh Topology & Discontinuity Integrity Audit

Audited across all 16 reconstructed `.ply` meshes (`4 scenes × 4 methods`) from [`src/stereo_qaoa/viz/recon_3d.py`](../src/stereo_qaoa/viz/recon_3d.py):
- **Edge-Length Gating Verification:** Code enforces `max_mesh_edge_m = 0.055 m` (`5.5 cm` orthogonal, `7.975 cm` diagonal — *earlier docs incorrectly wrote `10 cm`; fixed during this audit*).
- **Zero Bridging Triangles & Zero Degeneracies:** Across **all 16 meshes** (`588,063 – 659,637` triangles each), **`bridging_tris_gt_10cm = 0`**, **`degenerate_tris = 0`**, **`max_edge_mm = 73.45 – 79.74 mm`**, **`is_edge_manifold = True`**, and **`100%` have valid vertex colors and vertex normals**.

| Scene | Method | Vertices | Triangles | Mean Max Edge | 99th % Edge | Max Edge | Bridging >10 cm | Degenerate Tris | Edge-Manifold | Surface Area |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Motorcycle** | CUDA / **Real QPU** | `321,120 / 313,678` | `615,966 / 588,835` | `8.35 / 9.36 mm` | `40.3 / 47.9 mm` | `79.7 / 79.6 mm` | `0 / 0` | `0 / 0` | `True / True` | `7.60 / 8.13 m²` |
| **Piano** | CUDA / **Real QPU** | `330,881 / 329,495` | `644,083 / 638,688` | `7.16 / 8.07 mm` | `30.6 / 37.2 mm` | `79.2 / 79.6 mm` | `0 / 0` | `0 / 0` | `True / True` | `6.09 / 6.86 m²` |
| **Adirondack** | CUDA / **Real QPU** | `332,934 / 331,064` | `649,129 / 642,356` | `4.84 / 5.50 mm` | `20.0 / 28.8 mm` | `73.5 / 78.3 mm` | `0 / 0` | `0 / 0` | `True / True` | `3.06 / 3.52 m²` |
| **Playtable** | CUDA / **Real QPU** | `322,911 / 314,513` | `622,211 / 595,903` | `7.01 / 7.91 mm` | `31.2 / 39.6 mm` | `79.5 / 79.6 mm` | `0 / 0` | `0 / 0` | `True / True` | `6.19 / 6.97 m²` |

---

## 4. Direct Visual Inspection Findings Across All 4 Uniform-Camera & Clay-Shaded Sheets

All 8 newly rendered audit sheets (`final_audit/final_visual_results/{Scene}_uniform_3d_comparison_sheet.png` and `{Scene}_3d_mesh_shaded_audit.png`) use a **strictly identical Ground-Truth-anchored camera center, distance, and 3 viewpoints** (`Front`, `Side-Oblique`, `Elevated Oblique`) so no bad region is cropped or hidden:

1. **`Motorcycle` (Strong — `F@50 = 95.5%` QPU / `97.6%` CUDA):** Crisp red tank, chrome engine, exhaust, wheels, floor, and garage shelves across all angles; zero bridging artifacts; real QPU visually outperforms CPU `StereoSGBM` (`F@50 = 94.7%`) and closely tracks CUDA SGM.
2. **`Adirondack` (Strongest Relative QPU Result — `F@50 = 96.4%` QPU / `98.2%` CUDA):** Every wooden chair slat, yellow mug, Algorithms textbook, red knitted blanket, and wall map is sharply separated in both RGB and pure clay shading; real QPU completely eliminates CPU `StereoSGBM`'s horizontal left-edge streaking (`10.15 mm` vs `17.83 mm` Chamfer).
3. **`Piano` (Dense Indoor Realism — `F@50 = 80.7%` QPU / `83.2%` CUDA):** Highly recognizable upright piano keys, open sheet music, bench, acoustic guitar, glowing lamp, and side table; both CUDA and QPU have expected occlusion openings behind the lamp shade and guitar body (two-view stereo visibility limit) and slight fine surface micro-rippling on the flat beige upper wall visible in clay normal shading.
4. **`Playtable` (Recognizable Foreground, Visible Left-Border Defect — `F@50 = 87.4%` QPU / `96.9%` CUDA):** The white playtable, colorful toy blocks, chairs, basket, and plush shelves are clean and recognizable (`5.03 mm` median accuracy), **however** visual inspection cleanly exposes a floating depth-misplaced sliver along the far-left carpet/shelf border (`x < 65 px`, unseen in right camera) that pushes real QPU mean accuracy to `44.8 mm` and Chamfer $L_1$ to `31.4 mm` (`L_2 = 163.3 mm`). As proven in [`quantum_ablation_study.md`](quantum_ablation_study.md), a directional right-to-left background proposal resolves this artifact cleanly.

**Overall 3D Winner:** **Native CUDA AD-Census SGM** produces the cleanest, highest-F-score 3D point clouds and smoothest meshes on all 4 scenes (`F@50 = 83.2%–98.2%`, `Chamfer L1 = 8.0–28.7 mm`). **Real IBM `ibm_kingston` QPU** successfully reconstructs all 4 scenes into recognizable 305k–322k-point dense RGB 3D models and outperforms CPU `StereoSGBM` on 3 of 4 scenes (`Motorcycle`, `Piano`, `Adirondack`).
