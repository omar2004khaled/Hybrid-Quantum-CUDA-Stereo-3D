# Hybrid Quantum–CUDA Stereo 3D Reconstruction

> **Academic Research Project** — Department of Computer and Systems Engineering, Faculty of Engineering, Alexandria University  
> **Author:** Omar Khaled Hussein (Student ID: 22010962)  
> **Final Deliverables:** [**1-Page Proposal (PDF)**](final_submission/proposal/project_proposal.pdf) | [**2-Page Technical Report (PDF)**](final_submission/report/research_report_2pages.pdf) | [**Full 16-Page Extended Report (PDF)**](final_submission/report/research_report.pdf) | [**20-Slide Presentation (PPTX)**](final_submission/presentation/final_presentation.pptx) | [**Master Benchmark CSV**](outputs/v2_benchmarks/final_benchmark_results.csv)

A complete multi-scene stereo 3D reconstruction research system comparing **Classical CPU (`OpenCV StereoSGBM`)**, **Native NVIDIA CUDA (`sm_86` AD-Census + 8-Direction SGM)**, **Classical Simulated Annealing (SA)**, **Ideal & Heron-Noisy QAOA Simulators**, and **Live Gate-Based IBM Quantum Hardware (`ibm_kingston`, 156-qubit Heron rev 2)** across **4 calibrated Middlebury 2014 scenes**.

---

## System Architecture

![Hybrid Quantum-CUDA System Architecture](final_submission/report/figures/fig_architecture.png)

---

## Verified Results Across 4 Middlebury 2014 Scenes (`W = 720`, `D = 80`)

All 24 accuracy metrics match raw Middlebury `disp0.pfm` ground truth to `0.000000 px` ([`outputs/v2_benchmarks/final_benchmark_results.csv`](outputs/v2_benchmarks/final_benchmark_results.csv)). Lower MAE is better.

| Scene (GT Density) | CPU `StereoSGBM` | **CUDA AD-Census SGM** | Classical SA | Ideal QAOA Sim | Noisy QAOA Sim | **Real IBM QPU (`ibm_kingston`)** | QPU vs. SA (Wilcoxon $p$) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Motorcycle** *(97.2%)* | 1.939 | **1.136** | 1.901 | 1.839 | 1.894 | **1.892** *(−38.5% vs v1 `3.076`)* | $p = 0.979$ (NS) |
| **Piano** *(94.2%)* | 1.906 | **1.475** | 1.569 | 1.565 | 1.572 | **1.561** *(beats CPU, $p=10^{-16}$)* | $p = 0.215$ (NS) |
| **Adirondack** *(99.4%)* | 2.643 | **1.513** | 1.637 | 1.633 | 1.673 | **1.615** *(−38.9% vs CPU, $p=10^{-32}$)* | $p = 0.304$ (NS) |
| **Playtable** *(96.9%)* | 1.487 | **0.899** | 2.641 | 2.424 | 2.549 | 2.620 *(left-occ trap; interior `1.55`)* | $p = 0.169$ (NS) |

### Key Verified Takeaways
- **Live Real IBM QPU Evidence:** **58 / 58 `DONE` jobs** on real `ibm_kingston` (`simulator=False`, `578/578` PUBs matched, `591,360` shots, **100% feasible** zero-penalty Binary Fusion-Move bitstrings, `100%` superpixel graph coverage `221 -> 1,073`), using **`4.638904 RUs`** (`314 s` billed QPU) with **`5.361096 RUs` (53.61%)** monthly quota preserved.
- **Controlled Ablation:** Live `ibm_kingston` decisions cut refined MAE by **`−0.435 px` (`Motorcycle`), `−1.045 px` (`Piano`), `−1.063 px` (`Adirondack`), and `−0.267 px` (`Playtable`)** over classical local initialization under identical refinement (`0.0 px` bit-for-bit replay).
- **Native CUDA Speedup (RTX 3060 `sm_86`, 6 GB VRAM):** **`86.0×–99.0×` end-to-end wall** (**`330.0×–375.9×` kernel-only**) identical AD-Census speedup (`3.5×10⁻⁸ – 1.1×10⁻⁷` CPU parity; `87.0%` peak live NVML SM utilization), and **`77.4–77.9 ms` median wall** CUDA 8-dir SGM (`6.27×–6.74×` median / `4.66×–4.98×` mean speedup vs. CPU `StereoSGBM`).
- **Calibrated 3D Reconstructions:** `305k–327k` clean RGB points and `589k–660k` edge-manifold triangles/scene (`0` bridging triangles `> 10 cm`); CUDA leads all 4 scenes (`8.0–28.7 mm` Chamfer $L_1$, `83.2%–98.2%` F@50mm), while Real IBM QPU ranks 2nd overall and beats CPU `StereoSGBM` on 3/4 scenes.
- **Honest Scientific Verdict:** No quantum advantage is observed today—Real QPU statistically ties Classical SA (`Wilcoxon p = 0.169–0.979`, median diff `0.000 px`), while dense CUDA SGM remains significantly more accurate and `> 2,200×` faster (`0.078 s` vs `170–233 s` cloud wall / `70 s` billed QPU).

---

## Selected Visuals

| Controlled Ablation & Statistical CIs | 12-Stage Runtime & IBM RU Ledger |
|---|---|
| ![Ablation & Stats](final_submission/report/figures/fig_ablation_and_stats.png) | ![Runtime & RU Budget](final_submission/report/figures/fig_runtime_and_ru_budget.png) |

| Adirondack — 3D Audit (`F@50 = 96.4%` QPU) | Motorcycle — 3D Audit (`F@50 = 95.5%` QPU) |
|---|---|
| ![Adirondack 3D](final_submission/report/figures/Adirondack_uniform_3d_comparison_sheet.png) | ![Motorcycle 3D](final_submission/report/figures/Motorcycle_uniform_3d_comparison_sheet.png) |

---

## Repository Structure

```text
├── configs/                # Middlebury v2 dataset & experiment configs
├── cuda/                   # Native sm_86 CUDA C++ kernels (stereo_kernels.cu) + build script
├── src/stereo_qaoa/        # Core Python library (CUDA wrapper, QUBO/QAOA, hierarchy, 3D viz)
├── scripts/                # Core runnable pipeline, IBM QPU runner & Open3D 3D viewer
├── outputs/                # Verified live IBM QPU job JSONs (v2_ibm_qpu/) & master benchmark CSV
└── final_submission/
    ├── proposal/           # 1-page academic project proposal (LaTeX + project_proposal.pdf)
    ├── report/             # 2-page IEEE report (research_report_2pages.pdf) + full 16-page report (research_report.pdf)
    └── presentation/       # 20-slide final_presentation.pptx, generator & speaker script
```

---

## Setup & Reproduction

### 1. Environment & Native CUDA Build (`RTX 3060 sm_86`)
```powershell
uv venv .venv --system-site-packages
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
powershell -ExecutionPolicy Bypass -File cuda\build_cuda.ps1
```

### 2. Run Offline Pipelines & Interactive 3D Viewer (No IBM Credentials Needed)
Download the 4 Middlebury 2014 scenes (`Motorcycle-perfect`, `Piano-perfect`, `Adirondack-perfect`, `Playtable-perfect`) from the URLs in [`configs/datasets_v2.yaml`](configs/datasets_v2.yaml) into `data/raw/middlebury2014/`, then run:
```powershell
# Reproduce 4-scene CPU, CUDA, Classical SA, Ideal & Noisy QAOA benchmarks (seed=42)
.venv\Scripts\python.exe scripts/v2_04_validate_sim_all_scenes.py

# Generate 3D PLY point clouds, discontinuity-gated meshes & comparison renders
.venv\Scripts\python.exe scripts/v2_06_generate_final_3d_and_charts.py

# Open interactive Open3D 3D viewer (rotate, zoom, pan)
.venv\Scripts\python.exe scripts/view_3d.py outputs/v2_recon_3d/Adirondack_v2_IBM_QPU_mesh.ply --mesh
```

### 3. Optional IBM Quantum Hardware Execution
IBM credentials are kept **strictly outside** the repository in `~/.qiskit/qiskit-ibm.json`:
```powershell
.venv\Scripts\python.exe scripts/00_configure_ibm_local.py
.venv\Scripts\python.exe scripts/v2_05_run_ibm_qpu_v2.py --backend ibm_kingston --probe-only --shots 1024
```

---

## Attribution & Licensing
- **Middlebury Stereo 2014:** D. Scharstein et al., GCPR 2014 (`https://vision.middlebury.edu/stereo/data/scenes2014/`). Raw archives are excluded via `.gitignore` and remain under Middlebury's CC-BY 4.0 / academic attribution terms.
- **Code Authorship:** Authored by Omar Khaled Hussein (Alexandria University).
