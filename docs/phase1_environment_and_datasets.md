# Phase 1 Report — Environment Inspection & Stereo Dataset Selection

## 1. Verified Hardware & Software Environment

Captured reproducibly via `scripts/01_inspect_env.py` (`outputs/env_report.json`):

| Component | Verified Value |
|---|---|
| Operating System | Windows 11 Pro for Workstations (`10.0.26300`, 64-bit) |
| CPU | 12th Gen Intel Core i7-12700H (14 physical cores, 20 logical threads) |
| System RAM | 31.69 GiB total |
| Disk Space (`E:\`) | 298.3 GB free (project workspace, venv, datasets, and outputs reside on `E:\`) |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB VRAM, Compute Capability 8.6 (Ampere) |
| NVIDIA Driver / CUDA Toolkit | Driver `610.60`, CUDA UMD `13.3`, `nvcc 13.5.79` + MSVC BuildTools 2022 (`cl.exe 14.44`) |
| Python Environment | Python 3.13.5 (isolated `.venv` on `E:\Parallel project\.venv`) |
| Vision & Scientific Stack | `opencv-python 5.0.0`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-image 0.26.0`, `torch 2.11.0+cu128` |
| Quantum Stack | `qiskit 2.6.3`, `qiskit-aer 0.18.4`, `qiskit-ibm-runtime 0.53.0` |
| 3D Visualization & Telemetry | `open3d 0.20.0`, `plotly 7.2.0`, `plyfile 1.1.5`, `nvidia-ml-py 13.620.70` |
| Native CUDA Library | `cuda/build/stereo_cuda.dll` compiled cleanly for `sm_86` via `cuda/build_cuda.ps1` |

## 2. Candidate Stereo Dataset Evaluation

We downloaded and evaluated **9 real calibrated stereo scenes** across **Middlebury 2014** (5 high-resolution full-RGB structured-light scenes + 1 `imperfect` pair for rectification testing) and **ETH3D Two-View Stereo** (4 real architectural/outdoor laser-scanned scenes).

Visual inspection contact sheet: [`outputs/dataset_selection/candidates_contact_sheet.png`](../outputs/dataset_selection/candidates_contact_sheet.png)  
Raw quantitative metrics: [`outputs/dataset_selection/candidate_metrics.json`](../outputs/dataset_selection/candidate_metrics.json)

| Rank | Scene ID | Dataset | Resolution | Mean Grad | GT Valid % | Δ Disparity (p95−p05) | Depth Ratio (p95/p05) | Epipolar \|dy\| (med) | Composite Score |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **Motorcycle-perfect** *(Selected)* | Middlebury 2014 | 2964×2000 (RGB) | 68.48 | 97.2% | 181.6 px | 2.10× | 0.435 px | **89.6** |
| 2 | **Vintage-perfect** *(Selected)* | Middlebury 2014 | 2912×1924 (RGB) | 51.34 | 97.0% | 350.4 px | 2.56× | 0.218 px | **88.1** |
| 3 | Backpack-perfect | Middlebury 2014 | 2940×2016 (RGB) | 55.44 | 97.6% | 155.1 px | 1.40× | 0.929 px* | 82.8 |
| 4 | ETH3D-facade_1s | ETH3D | 707×425 (Gray) | 59.57 | 70.4% | 14.4 px | 8.21× | 0.107 px | 79.5 |
| 5 | Piano-perfect | Middlebury 2014 | 2820×1920 (RGB) | 33.47 | 94.2% | 100.1 px | 1.55× | 0.246 px | 66.2 |
| 6 | ETH3D-playground_1l | ETH3D | 941×490 (Gray) | 53.53 | 49.6% | 15.1 px | 5.47× | 0.200 px | 64.9 |
| 7 | **Adirondack-perfect** *(Selected)* | Middlebury 2014 | 2880×1988 (RGB) | 29.43 | **99.4%** | 143.1 px | 1.58× | **0.139 px** | **64.6** |
| 8 | ETH3D-delivery_area_1l | ETH3D | 942×489 (Gray) | 24.74 | 74.8% | 13.6 px | 5.94× | 0.120 px | 54.5 |
| 9 | ETH3D-terrains_1l | ETH3D | 940×491 (Gray) | 31.35 | 88.3% | 9.1 px | 1.38× | 0.107 px | 53.0 |

*\*Backpack's repetitive wire mesh grid produces a higher SIFT matching outlier tail on the foreground grating.*

### Why These 3 Scenes Were Selected (and Why ETH3D Low-Res Was Deprioritized)

1. **Motorcycle-perfect (Middlebury 2014)**: Top composite score (89.6/100). Rich mechanical geometry (tank, handlebars, engine block, wheels, exhaust) in clear foreground separation against a detailed workshop backdrop (depth 2.22–4.65 m), with 97.2% subpixel structured-light GT. Produces an immediately recognizable, crisp 3D point cloud.
2. **Vintage-perfect (Middlebury 2014)**: Second-highest composite score (88.1/100) with the **widest depth separation** among RGB candidates (2.56× ratio, 1.35–3.46 m, 350.4 px full-res disparity span). Combines sharp high-contrast edges (keyboards, books, posters) with smooth beige computer housings that directly test MRF smoothness regularization.
3. **Adirondack-perfect (Middlebury 2014)**: Highest ground-truth completeness (**99.4%**) and tightest epipolar alignment (**0.139 px**). Features an iconic 3D wooden chair, folded red throw blanket, stacked books, and background map wall. Its larger low-texture regions (55.3%) create a scientifically informative stress test where local matching alone is noisy and spatial MRF/QAOA optimization provides measurable gains.
4. **Why ETH3D Two-View scenes were not selected as primary 3D scenes**: Visual inspection of the contact sheet revealed that ETH3D low-resolution two-view stereo images are **monochrome grayscale**, have **compressed disparity ranges (9–15 px)**, and have **sparser LiDAR GT (49.6–74.8% on outdoor scenes)** due to sky/window dropouts. While valuable for sparse benchmarking, Middlebury 2014 delivers full RGB texture, 10–25× richer disparity resolution, and >97% dense ground truth for superior 3D reconstruction quality.
5. **Rectification validation scene**: We additionally retain **Motorcycle-imperfect** (Middlebury 2014) to demonstrate and quantitatively validate epipolar rectification on genuinely miscalibrated real stereo imagery.

## 3. Dataset Attribution
- **Middlebury 2014**: D. Scharstein, H. Hirschmüller, Y. Kitajima, G. Krathwohl, N. Nešić, X. Wang, and P. Westling, *"High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth,"* GCPR 2014. `https://vision.middlebury.edu/stereo/data/scenes2014/`
- **ETH3D**: T. Schöps, J. L. Schönberger, S. Galliani, T. Sattler, K. Schindler, M. Pollefeys, and A. Geiger, *"A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos,"* CVPR 2017. `https://www.eth3d.net/`
