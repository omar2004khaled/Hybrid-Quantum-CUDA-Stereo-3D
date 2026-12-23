# Hybrid Quantum–CUDA Stereo 3D Reconstruction

> **Academic Research Project** — Department of Computer and Systems Engineering, Faculty of Engineering, Alexandria University  
> **Author:** Omar Khaled Hussein (Student ID: 22010962)  
> **Final Deliverables:** [**LaTeX Research Report (PDF)**](final_submission/report/research_report.pdf) | [**20-Slide Presentation (PPTX)**](final_submission/presentation/final_presentation.pptx) | [**Speaker Script**](final_submission/presentation/presentation_script.md) | [**Independent Scientific Audit**](final_audit/final_research_audit.md)

A complete, independently audited, multi-scene research system comparing **Classical CPU (`OpenCV StereoSGBM`)**, **Native CUDA (`sm_86` AD-Census + 8-Direction SGM)**, **Classical Simulated Annealing (SA)**, **Ideal & Heron-Noisy QAOA Simulators**, and **Actual Gate-Based IBM Quantum Hardware (`ibm_kingston`, 156-qubit Heron rev 2)** for dense stereo disparity estimation and calibrated RGB 3D reconstruction across **4 Middlebury 2014 stereo scenes**.

> **Central Research Question:** *Can gate-based QAOA executing on a real IBM quantum processor meaningfully contribute to stereo disparity optimization, and how do its disparity accuracy, optimization quality, 3D geometry, and runtime compare fairly against classical CPU, native CUDA, and equal-objective classical heuristics?*

---

## System Architecture

![Hybrid Quantum-CUDA System Architecture](final_submission/supplementary/visuals/fig_architecture.png)

```mermaid
flowchart TD
    IN["Calibrated Stereo Pair (Middlebury 2014)<br/>im0.png, im1.png, calib.txt, disp0.pfm"] --> PREP["Stage A: Common Preprocessing (CPU)<br/>Load, Scale (720px), Rectify, Validate Epipolar |dy| <= 0.14 px"]
    PREP --> CPU["Classical CPU Baseline<br/>OpenCV StereoSGBM + Occlusion Fill (~501 ms)"]
    PREP --> CUDA_CV["Stage B: Native CUDA Kernels (cuda/stereo_kernels.cu, sm_86)<br/>Dual-View 9x7 62-bit Census + AD + Sobel_x + Bilateral (21 ms GPU)"]
    CUDA_CV --> CUDA["Native CUDA Classical Baseline (Strictly Isolated)<br/>8-Dir GPU SGM + Subpixel WTA + LRC + Joint Bilateral (77.4–77.9 ms med)"]
    CUDA_CV --> HIER["Stage C: v2 Hierarchical Edge-Aligned Superpixels<br/>Local Dual-View LRC Confidence u_r + Coarse 221 -> Fine 1,073 Regions"]
    HIER --> QUBO["Exact Binary Fusion-Move QUBO -> Ising H_C (Zero Penalty)<br/>Truncated Huber Penalty + 4-Color Overlapping 5x5 (25q) Tiles"]
    QUBO --> SIM["Controlled Same-QUBO Baselines<br/>Classical SA | Ideal Aer MPS | Noisy Heron Aer"]
    QUBO --> QPU["Stage D: Real IBM Quantum QPU (ibm_kingston, 156q)<br/>12 Batched SamplerV2 Jobs = 138 x 25q Circuits (100% Graph Coverage)"]
    SIM --> POST["Stage E: Identical Surface Recovery<br/>Same-Surface Slanted Planes + Narrow-Band CUDA Subpixel (±4 px)"]
    QPU --> POST
    CPU --> EVAL["Stage F: Independent Statistical & 3D Audit<br/>Disparity MAE, Wilcoxon Tests, Controlled A-G Ablation, 3D Chamfer & Meshes"]
    CUDA --> EVAL
    POST --> EVAL
```

---

## Independently Audited Results Across All 4 Middlebury 2014 Scenes (`W = 720`, `D = 80`)

All 24 accuracy metrics below were independently recalculated directly from raw Middlebury `disp0.pfm` ground truth and saved `.npy` maps with **`0.000000 px`** discrepancy ([`final_audit/final_benchmark_results.csv`](final_audit/final_benchmark_results.csv)). Lower MAE and Chamfer are better; higher F-score is better.

### 1. Disparity MAE Comparison (px, lower is better)

| Scene (GT Density) | CPU `StereoSGBM` | **CUDA AD-Census SGM** | Classical SA | Ideal QAOA Sim | Noisy QAOA Sim | **Real IBM QPU (`ibm_kingston`)** | QPU vs. SA (Wilcoxon $p$) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Motorcycle** *(97.2%)* | 1.939 | **1.136** | 1.901 | 1.839 | 1.894 | **1.892** *(−38.5% vs v1 `3.076`)* | $p = 0.979$ (NS) |
| **Piano** *(94.2%)* | 1.906 | **1.475** | 1.569 | 1.565 | 1.572 | **1.561** *(beats CPU, $p=10^{-16}$)* | $p = 0.215$ (NS) |
| **Adirondack** *(99.4%)* | 2.643 | **1.513** | 1.637 | 1.633 | 1.673 | **1.615** *(−38.9% vs CPU, $p=10^{-32}$)* | $p = 0.304$ (NS) |
| **Playtable** *(96.9%)* | 1.487 | **0.899** | 2.641 | 2.424 | 2.549 | 2.620 *(left-occ trap; interior `1.55`)* | $p = 0.169$ (NS) |

### 2. Verified 3D Geometry, CUDA Speedup & IBM Quantum Evidence

- **Live-Verified Real IBM Quantum Hardware (`ibm_kingston`, Heron R2, `simulator=False`):**
  - **58 / 58 `DONE` jobs** (`9` v1 + `1` v2 probe + `48` v2 multi-scene), **578 / 578 PUB circuits (100.00%)** verified live bit-for-bit against IBM Quantum Cloud, **`591,360` shots**, **100.0% feasible bitstrings** (zero-penalty Binary Fusion-Move vs. 82.7% infeasible one-hot shots), **100% superpixel graph coverage** (`221/221` coarse + `1,073/1,073` fine per scene — *clearly distinct from 1-to-1 pixel qubits*).
  - **Exact 6-Decimal Quota Match:** **`4.638904 RUs`** (`314.0 s` billed QPU time) consumed out of `10.0 RUs` free monthly Open Plan, preserving **`5.361096 RUs` (53.61%)** untouched.
- **Controlled Quantum Ablation (Bit-for-Bit QPU Replay `0.0 px` Diff):**
  - Under identical initialization and identical post-refinement, live `ibm_kingston` decisions cut refined MAE by **`−0.435 px` (`Motorcycle`)**, **`−1.045 px` (`Piano`)**, **`−1.063 px` (`Adirondack`)**, and **`−0.267 px` (`Playtable`)** over Fine No-MRF — delivering **3.2×–3.5× larger gain** than all classical post-refinement combined on `Piano` and `Adirondack` (`76.6%–85.7%` beneficial flips).
- **Synchronized Native CUDA Performance (RTX 3060 Laptop GPU, `sm_86`, 6 GB VRAM):**
  - **Identical AD-Census Cost Volume:** **`86.0×–99.0×` end-to-end wall speedup** (including PCIe & allocation) and **`330.0×–375.9×` GPU kernel-only speedup**, matching pure CPU reference to `3.5×10⁻⁸ – 1.1×10⁻⁷` mean abs diff with **`82.7%` mean / `87.0%` peak live NVML SM utilization**.
  - **End-to-End Classical Stereo:** Native CUDA 8-dir SGM executes in **`77.4–77.9 ms` median wall time** (`104–108 ms` mean; `340–348 MB` VRAM), achieving **`6.27×–6.74×` median (`4.66×–4.98×` mean)** speedup over CPU `StereoSGBM` (`493–520 ms`, of which `~21 ms` is C++ SGBM core and `~480 ms` is Python occlusion fill) while cutting MAE by `23%–43%`.
- **Calibrated 3D Point Clouds & Discontinuity-Gated Meshes:**
  - `305k–327k` clean RGB points and `589k–660k` edge-manifold triangles per scene (`5.5 cm` orth / `8.0 cm` diag cutoff; **`0` bridging triangles `> 10 cm`**, **`0` degenerate triangles**).
  - CUDA SGM leads all 4 scenes (`8.0–28.7 mm` Chamfer $L_1$, `83.2%–98.2%` F@50mm); **Real IBM QPU ranks 2nd overall** (`4.4–6.7 mm` median accuracy, beating CPU `StereoSGBM` on `Motorcycle`, `Piano`, and `Adirondack`).
- **Honest Scientific Conclusion (No Quantum Advantage Claimed):**
  - Real `ibm_kingston` QPU reliably executes full-scene MRF optimization and matches equal-shot Ideal QAOA within its 95% CI on all 4 scenes, **but does not statistically outperform Classical SA** (`Wilcoxon p = 0.169–0.979`, median block diff `0.000 px`), while dense CUDA SGM remains both significantly more accurate ($p \le 2.2\times10^{-4}$) and `> 2,200×` faster in wall-clock time (`0.078 s` vs `170–233 s` cloud wall / `70 s` billed QPU). `Playtable`'s left-border sliver (`2.620 px`) was root-caused to an occlusion-proposal trap and verified locally at zero RU cost (`1.557 px` Ideal QAOA, `−82.4%` left-occ MAE).

---

## Selected Visual Results

| Controlled Ablation & Statistical Tests | 12-Stage Runtime & Verified IBM RU Ledger |
|---|---|
| ![Ablation & Stats](final_submission/supplementary/visuals/fig_ablation_and_stats.png) | ![Runtime & RU Budget](final_submission/supplementary/visuals/fig_runtime_and_ru_budget.png) |

| Adirondack — Uniform-Camera 3D Audit (`F@50 = 96.4%` QPU) | Motorcycle — Uniform-Camera 3D Audit (`F@50 = 95.5%` QPU) |
|---|---|
| ![Adirondack 3D](final_submission/supplementary/visuals/Adirondack_uniform_3d_comparison_sheet.png) | ![Motorcycle 3D](final_submission/supplementary/visuals/Motorcycle_uniform_3d_comparison_sheet.png) |

---

## Final Submission & Documentation Map

- **Academic Report (LaTeX + Compiled PDF):** [`final_submission/report/research_report.pdf`](final_submission/report/research_report.pdf) ([Source & build guide](final_submission/report/README.md))
- **20-Slide Engineering Presentation + Script:** [`final_submission/presentation/final_presentation.pptx`](final_submission/presentation/final_presentation.pptx) | [`presentation_script.md`](final_submission/presentation/presentation_script.md)
- **Independent Scientific Audit Suite:** [`final_audit/final_research_audit.md`](final_audit/final_research_audit.md) | [`verified_quantum_execution.md`](final_audit/verified_quantum_execution.md) | [`cuda_performance_report.md`](final_audit/cuda_performance_report.md) | [`statistical_benchmark_report.md`](final_audit/statistical_benchmark_report.md) | [`quantum_ablation_study.md`](final_audit/quantum_ablation_study.md) | [`3d_reconstruction_quality_report.md`](final_audit/3d_reconstruction_quality_report.md)
- **Supplementary Audited Tables & Reproduction Guide:** [`final_submission/supplementary/`](final_submission/supplementary/) | [`FINAL_SUBMISSION_CHECKLIST.md`](final_submission/FINAL_SUBMISSION_CHECKLIST.md)
- **Original Technical Docs (v1 + v2):** [`docs/technical_report.md`](docs/technical_report.md), [`docs/quantum_formulation.md`](docs/quantum_formulation.md), [`docs/hardware_execution_report.md`](docs/hardware_execution_report.md)

---

## Environment, Installation & Full Reproduction

### Verified Reference Environment
- **OS / CPU:** Windows 11 Pro 64-bit, Intel Core i7-12700H (14C/20T), 31.7 GiB RAM
- **GPU / CUDA:** NVIDIA GeForce RTX 3060 Laptop GPU (`6,144 MiB` VRAM, Compute Capability `8.6`), `nvcc 13.5.79` + MSVC 2022
- **Python Stack:** Python `3.13.5`, `qiskit 2.6.3`, `qiskit-aer 0.18.4`, `qiskit-ibm-runtime 0.53.0`, `opencv-python 5.0.0`, `open3d 0.20.0`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-image 0.26.0`, `pytest 9.1.1`

### 1. Install Dependencies & Compile Native CUDA Library (`sm_86`)
```powershell
uv venv .venv --system-site-packages
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
powershell -ExecutionPolicy Bypass -File cuda\build_cuda.ps1
```

### 2. Download Middlebury 2014 Datasets (Not Redistributed in Git)
```powershell
.venv\Scripts\python.exe scripts/v2_02_dataset_screening.py
```

### 3. Run Offline Benchmarks, 3D Reconstruction & Test Suite (Zero IBM Credentials Required)
```powershell
# Automated verification suite (18/18 tests: CUDA parity, QUBO exactness, QPU replay, zero-secret scan)
.venv\Scripts\python.exe -m pytest -v

# Reproduce 4-scene CPU, CUDA, Classical SA, Ideal QAOA, and Noisy QAOA benchmarks (seed=42)
.venv\Scripts\python.exe scripts/v2_04_validate_sim_all_scenes.py

# Reproduce 6-way disparity/depth/error sheets, 3D PLY clouds, meshes & renders
.venv\Scripts\python.exe scripts/v2_06_generate_final_3d_and_charts.py

# Reproduce independent final audit (offline, 0 IBM RUs spent)
.venv\Scripts\python.exe final_audit/scripts/audit_00_inventory.py
.venv\Scripts\python.exe final_audit/scripts/audit_02_cuda_benchmark.py
.venv\Scripts\python.exe final_audit/scripts/audit_04_ablation_and_playtable.py
.venv\Scripts\python.exe final_audit/scripts/audit_05_3d_geometry_and_visuals.py
.venv\Scripts\python.exe final_audit/scripts/audit_03_accuracy_and_stats.py

# Interactive Open3D Viewer (rotate, zoom, pan)
.venv\Scripts\python.exe scripts/view_3d.py outputs/v2_recon_3d/Adirondack_v2_IBM_QPU_mesh.ply --mesh
```

### 4. IBM Quantum Authentication & Hardware Branch (Optional)
> **Credential Security:** IBM Quantum credentials are stored strictly **outside** this repository in `~/.qiskit/qiskit-ibm.json` and are never committed, hardcoded, printed, or archived in logs or reports.

```powershell
# 1. Configure local IBM Quantum Platform credentials outside the repository
.venv\Scripts\python.exe scripts/00_configure_ibm_local.py

# 2. Read-only live verification of all 58 archived jobs (0.000000 RUs consumed)
.venv\Scripts\python.exe final_audit/scripts/audit_01_quantum_live_and_qubo.py

# 3. Optional NEW hardware runs (~1.043 RUs/scene; guarded by --reserve-ru)
.venv\Scripts\python.exe scripts/v2_05_run_ibm_qpu_v2.py --backend ibm_kingston --probe-only --shots 1024
```

---

## Dataset Attribution & Licensing Notice
- **Middlebury Stereo 2014:** D. Scharstein et al., *High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth*, GCPR 2014 (`https://vision.middlebury.edu/stereo/data/scenes2014/`). Raw dataset archives are **not redistributed** in this repository (`data/raw/` is git-ignored) and remain subject to Middlebury's CC-BY 4.0 / academic research attribution terms.
- **ETH3D Stereo:** T. Schöps et al., CVPR 2017 (`https://www.eth3d.net/`), screened during dataset selection and likewise not redistributed in this repository.
- **Project Code Licensing:** All original code, documentation, and figures are authored by Omar Khaled Hussein (Alexandria University). No open-source license file has been added automatically; the author may choose and add an appropriate `LICENSE` file (e.g., MIT or Academic Research License) upon institutional approval.
