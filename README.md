# Hybrid Quantum–CUDA Stereo 3D Reconstruction

A complete, forensically audited, multi-scene research system comparing **Classical CPU (`StereoSGBM`)**, **Native CUDA (`sm_86` AD-Census + 8-Direction SGM)**, **Classical Simulated Annealing**, **Ideal & Noisy QAOA Simulators**, and **Actual Gate-Based IBM Quantum Hardware (`ibm_kingston`, 156-qubit Heron R2)** for dense stereo disparity optimization and RGB 3D reconstruction across **4 calibrated Middlebury 2014 stereo scenes**.

> **Central Research Question:** *Can gate-based QAOA running on a real IBM quantum processor genuinely contribute to full-image stereo disparity optimization, and how does its accuracy, optimization quality, and runtime compare with classical CPU and native CUDA approaches?*

---

## Key Verified Results Across All 4 Real `ibm_kingston` QPU Scenes (`720 px` width, `D=80`)

| Scene | CPU `StereoSGBM` MAE / Depth / Chamfer | Native CUDA SGM MAE / Depth / Chamfer | v2 Hybrid Classical SA MAE / Depth | v2 Ideal QAOA Sim MAE / Depth | **v2 REAL IBM QPU (`ibm_kingston`) MAE / Depth / Chamfer** | Real QPU Coverage & Cost |
|---|---|---|---|---|---|---|
| **Motorcycle** *(v1 QPU: `3.076 px` / `20.1 mm`)* | `1.939 px` / `0.112 m` / `15.7 mm` | **`1.136 px`** / **`0.069 m`** / **`10.5 mm`** | `1.901 px` / `0.100 m` | `1.839 px` / `0.097 m` | **`1.892 px`** / **`0.100 m`** / **`12.6 mm`** *(−38.5% vs v1, beats CPU!)* | `221→1,073` (100%), 12 DONE jobs, `1.043 RU` |
| **Piano** | `1.906 px` / `0.073 m` / `31.4 mm` | **`1.475 px`** / `0.0654 m` / **`28.7 mm`** | `1.569 px` / `0.0650 m` | `1.565 px` / `0.0649 m` | **`1.561 px`** / **`0.0647 m`** / **`29.6 mm`** *(beats CPU & beats CUDA Depth!)* | `221→1,073` (100%), 12 DONE jobs, `1.044 RU` |
| **Adirondack** | `2.643 px` / `0.083 m` / `17.8 mm` | **`1.513 px`** / **`0.043 m`** / **`8.0 mm`** | `1.637 px` / `0.049 m` | `1.633 px` / `0.049 m` | **`1.615 px`** / **`0.048 m`** / **`10.2 mm`** *(−38.9% vs CPU!)* | `221→1,073` (100%), 12 DONE jobs, `1.043 RU` |
| **Playtable** | `1.487 px` / `0.055 m` / `15.7 mm` | **`0.899 px`** / **`0.035 m`** / **`9.2 mm`** | `2.641 px` / `0.101 m` | `2.424 px` / `0.091 m` | `2.620 px` / `0.101 m` / `31.4 mm` *(beats v2 SA; wide left-occ stress test)* | `221→1,073` (100%), 12 DONE jobs, `1.044 RU` |

- **Live-Verified Real IBM Quantum Hardware Evidence:** **58 / 58 `DONE` jobs** across preserved v1 (`9` jobs) + v2 probe (`1` job) + v2 4-scene suite (`48` jobs) on **`ibm_kingston`** = **`578` real circuits**, **`591,360` verified shots**, **100.0% coarse (`221/221`) & fine (`1,073/1,073`) superpixel participation** on every v2 scene, zero failed jobs, zero simulator fallbacks.
- **Exact Free Open Plan Budget Accounting:** **`4.638904 RUs`** (`314 s` billed QPU) consumed out of `10.0 RUs` (`600 s`), preserving **`5.361096 RUs` (53.61%)** monthly free reserve with zero paid usage.
- **Native CUDA Speedup (RTX 3060 Laptop GPU, `sm_86`):** **463×–522×** faster cost-volume computation than CPU (`21–22 ms` dual-view GPU cost volume; **`90–94 ms`** warm end-to-end CUDA SGM using `340–348 MB` VRAM).
- **Dense RGB 3D Reconstructions:** `305k–327k` clean RGB 3D points and `588k–660k` discontinuity-aware mesh triangles per scene (`4.4–6.7 mm` median 3D error for real `ibm_kingston` QPU), plus 4-angle (`Front / Side / Elevated / Oblique`) renders, side-by-side 3D comparisons, and interactive WebGL/Open3D viewers.
- **Honest Scientific Conclusion:** Real IBM Heron QAOA genuinely optimizes full-image stereo MRFs (`< 0.4%` energy parity with Classical SA across 552 real 25q circuits) and outperforms OpenCV CPU `StereoSGBM` on 3 of 4 real 3D scenes—**yet no practical quantum advantage exists today**, as dense pixel-level Native CUDA SGM remains ~1,800×–2,500× faster (`0.09 s` vs `170–233 s` cloud wall / `70 s` billed QPU) and more accurate overall.

---

## System Architecture

```mermaid
flowchart TD
    IN["Calibrated Stereo Pair (Middlebury 2014)<br/>im0.png, im1.png, calib.txt, disp0.pfm"] --> PREP["Stage A: Common Preprocessing (CPU)<br/>Load, Scale (720px), Rectify, Validate Epipolar |dy| <= 0.14 px"]
    PREP --> CPU["Classical CPU Baseline<br/>OpenCV StereoSGBM + LRC Fill + Median"]
    PREP --> CUDA_CV["Stage B: Native CUDA Kernels (cuda/stereo_kernels.cu, sm_86)<br/>Dual-View Left & Right 9x7 62-bit Census + AD + Sobel_x + Bilateral"]
    CUDA_CV --> CUDA["Native CUDA Classical<br/>8-Dir GPU SGM DP + Subpixel WTA + LRC + Joint Bilateral"]
    CUDA_CV --> HIER["Stage C: v2 Hierarchical Edge-Aligned Superpixels<br/>Dual-View LRC Confidence u_r + Coarse 221 -> Fine 1,073 Regions"]
    HIER --> QUBO["Exact Binary Fusion-Move QUBO -> Ising H_C<br/>Truncated Huber Penalty + 4-Color Overlapping 5x5 (25q) Tiles"]
    QUBO --> SIM["Controlled Simulators<br/>Classical SA | Ideal Aer MPS | Noisy Heron Aer"]
    QUBO --> QPU["Stage D: Real IBM Quantum QPU (ibm_kingston, 156q)<br/>12 Batched SamplerV2 Jobs = 138 x 25q Circuits (100% Coverage)"]
    SIM --> POST["Stage E: Consistent Surface Recovery<br/>Same-Surface Slanted Planes + Narrow-Band CUDA Subpixel (±4 px)"]
    QPU --> POST
    CPU --> EVAL["Stage F: 6-Way Benchmarks, Unified E(D), 3D Chamfer Audit,<br/>Dense RGB Point Clouds, Discontinuity-Aware Meshes & 4-Angle Renders"]
    CUDA --> EVAL
    POST --> EVAL
```

---

## Research Documentation Suite

1. [**Technical Report (`docs/technical_report.md`)**](docs/technical_report.md) — Complete research paper & conclusions.
2. [**Quantum Formulation (`docs/quantum_formulation.md`)**](docs/quantum_formulation.md) — Mathematical MRF/QUBO/Ising derivations, Heron tile-scaling study (`25q–56q`, $p=1$ vs $p=2$), and 11-formulation ablation.
3. [**Dataset & Scene Selection (`docs/dataset_and_scene_selection.md`)**](docs/dataset_and_scene_selection.md) — 14-scene screening (Middlebury 2014 & ETH3D) with visual 3D previews and calibration audit.
4. [**Hardware Execution Report (`docs/hardware_execution_report.md`)**](docs/hardware_execution_report.md) — Live-verified registry of all 58 `ibm_kingston` jobs, ISA metrics, explicit coverage breakdown, and exact 6-decimal RU ledger.
5. [**Benchmark Results (`docs/benchmark_results.md`)**](docs/benchmark_results.md) — Consolidated 4-scene × 6-method End-to-End & Controlled Same-Representation tables, occlusion/boundary breakdown, 3D Chamfer audit, and separated runtimes.
6. [**Limitations & Future Work (`docs/limitations_and_future_work.md`)**](docs/limitations_and_future_work.md) — Hardware/algorithmic bottlenecks and technical roadmap.
7. [**Forensic Audit of v1 Baseline (`docs/forensic_audit_report.md`)**](docs/forensic_audit_report.md) — Independent live bit-for-bit verification of preserved v1 baseline (`outputs/phase5_ibm_qpu/`).
8. [**Slide-Ready Presentation Summary (`docs/presentation_summary.md`)**](docs/presentation_summary.md) — 10-slide executive deck referencing [`outputs/v2_presentation/fig1..4.png`](outputs/v2_presentation/).

---

## Installation & Full Reproduction

### 1. Environment & Native CUDA Build (`sm_86`)
```powershell
uv venv .venv --system-site-packages
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
powershell -ExecutionPolicy Bypass -File cuda\build_cuda.ps1
```

### 2. Run Automated Test Suite (16 Unit, Integration & Hardware Evidence Tests)
```powershell
.venv\Scripts\python.exe -m pytest -v
```

### 3. Reproduce the Complete v2 Multi-Scene Pipeline
```powershell
# Phase 1: Forensic audit of preserved v1 baseline (live IBM Quantum check)
.venv\Scripts\python.exe scripts/v2_01_forensic_audit.py

# Phase 2: Expanded 14-scene dataset screening & visual 3D previews
.venv\Scripts\python.exe scripts/v2_02_dataset_screening.py

# Phase 3: Heron tile-scaling study & 11-formulation ablation on Motorcycle
.venv\Scripts\python.exe scripts/v2_03_formulation_benchmark.py

# Phase 4: All 4 scenes across CPU, CUDA, v2 SA, v2 Ideal QAOA, v2 Noisy QAOA
.venv\Scripts\python.exe scripts/v2_04_validate_sim_all_scenes.py

# Phase 5–6: Real IBM Quantum QPU (credentials stored outside repo in ~/.qiskit/qiskit-ibm.json)
.venv\Scripts\python.exe scripts/00_configure_ibm_local.py
.venv\Scripts\python.exe scripts/v2_05_run_ibm_qpu_v2.py --backend ibm_kingston --probe-only --shots 1024
.venv\Scripts\python.exe scripts/v2_05_run_ibm_qpu_v2.py --backend ibm_kingston --scenes Motorcycle Piano Playtable Adirondack --shots 1024 --reserve-ru 3.5

# Phase 7: 6-way depth/disparity/error sheets, dense RGB 3D PLY/meshes, 4-angle renders, Chamfer audit & presentation charts
.venv\Scripts\python.exe scripts/v2_06_generate_final_3d_and_charts.py

# Phase 8: Independent live IBM hardware audit + final deliverable & zero-secret check
.venv\Scripts\python.exe scripts/v2_07_audit_v2_hardware.py --live-verify
.venv\Scripts\python.exe scripts/v2_08_verify_all_deliverables.py

# Interactive Open3D 3D Viewer (rotate, zoom, pan)
.venv\Scripts\python.exe scripts/view_3d.py outputs/v2_recon_3d/Motorcycle_v2_IBM_QPU_pointcloud.ply
.venv\Scripts\python.exe scripts/view_3d.py outputs/v2_recon_3d/Piano_v2_IBM_QPU_mesh.ply --mesh
```

---

## Security & Attribution
- IBM Quantum credentials are stored strictly outside this repository (`~/.qiskit/qiskit-ibm.json`) and are **never** hardcoded, printed, committed, or archived in logs or reports (verified automatically by `scripts/v2_08_verify_all_deliverables.py` and `pytest`).
- **Middlebury 2014:** D. Scharstein et al., GCPR 2014 (`https://vision.middlebury.edu/stereo/data/scenes2014/`).
- **ETH3D:** T. Schöps et al., CVPR 2017 (`https://www.eth3d.net/`).
