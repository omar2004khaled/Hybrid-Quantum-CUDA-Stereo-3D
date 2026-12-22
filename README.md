# Hybrid Quantum–CUDA Stereo 3D Reconstruction

A complete, scientifically honest research system comparing **Classical CPU**, **Native CUDA**, and **Hybrid CUDA + Real IBM Quantum QAOA (`ibm_kingston`)** stereo disparity optimization and dense RGB 3D reconstruction on calibrated Middlebury 2014 stereo scenes.

> **Central Research Question:** *Can QAOA running on a real IBM gate-based quantum processor contribute to stereo disparity optimization, and how does its accuracy, optimization quality, and runtime compare with classical CPU and CUDA approaches?*

---

## Key Verified Results (`Motorcycle`, `720×486`, `D=80`)

| Method | Execution Hardware | Region Coverage | Region MRF Energy $E_{\text{reg}}$ | Disparity MAE | Bad-2px % | Depth MAE | Wall Time | Resource Detail |
|---|---|---|---:|---:|---:|---:|---:|---|
| **CPU StereoSGBM** | Intel i7-12700H | Pixel-level | — | 1.939 px | 10.90% | 0.1123 m | 1.311 s | CPU only |
| **CUDA AD-Census SGM** | RTX 3060 (`sm_86`) | Pixel-level | — | **1.136 px** | **6.49%** | **0.0689 m** | **0.343 s** | `290.5 ms` GPU (`522×` cost speedup), `340 MB` VRAM |
| **Hybrid CUDA + Classical SA** | RTX 3060 + CPU SA | 221/221 (SA) | `100.38 → 97.29` | 3.070 px | 22.22% | 0.1568 m | 4.904 s | Same 24 QUBOs |
| **Hybrid CUDA + QAOA Ideal Sim** | RTX 3060 + Aer MPS | 221/221 (Sim) | `100.38 → 97.33` | 3.072 px | 22.43% | 0.1569 m | 5.472 s | Ideal simulator |
| **Hybrid CUDA + QAOA Noisy Sim** | RTX 3060 + Aer Heron | 221/221 (Noisy) | `100.38 → 97.32` | 3.051 px | 22.26% | 0.1563 m | 21.250 s | Heron noise model |
| **Hybrid CUDA + REAL IBM QPU** | **RTX 3060 + `ibm_kingston`** | **221/221 (100% QPU)** | **`100.38 → 97.48`** | **3.076 px** | **22.54%** | **0.1570 m** | **71.661 s** | **8/8 DONE jobs, `28.0 s` QPU (`0.3886 RU`), 24,576 shots** |

- **Real IBM QPU Coverage:** **221 / 221 SLIC superpixels (100.0%)** across 12 overlapping 25-qubit tiles × 2 Fusion-Move rounds = 24 ISA circuits (`mean 2Q CZ depth = 20.1`, `mean CZ gates = 79.7`, zero failed jobs, zero simulator fallbacks).
- **Real IBM Resource Budget:** `0.037275 RUs` (9q probe `dclglh4f4m3s73chm82g`, exact ground state hit on 49.0% of shots) + `0.388644 RUs` (full `Motorcycle`) = **`0.425919 RUs`** (`31.0 s`) out of `10.0 RUs` (`600 s`), preserving **95.74%** (`9.574 RUs`) of the monthly quota.
- **Dense 3D Reconstructions:** `317,365` clean RGB points (CUDA) and `288,424` clean RGB points (Real `ibm_kingston` QPU), plus discontinuity-aware 3D triangle meshes and interactive WebGL/Open3D viewers.

---

## System Architecture

```mermaid
flowchart TD
    IN["Calibrated Stereo Pair (Middlebury 2014)<br/>im0.png, im1.png, calib.txt, disp0.pfm"] --> PREP["Common Preprocessing (CPU)<br/>Load, Scale, Rectify, Validate Epipolar |dy|"]
    PREP --> CPU["Approach A: Classical CPU<br/>OpenCV StereoSGBM + LRC Fill + Median"]
    PREP --> CUDA_CV["Native CUDA Kernels (cuda/stereo_kernels.cu, sm_86)<br/>9x7 62-bit Census + AD + Sobel_x + Bilateral Cost Volume C(p,d)"]
    CUDA_CV --> CUDA["Approach B: Native CUDA Classical<br/>8-Dir GPU SGM DP + Subpixel WTA + LRC + Joint Bilateral"]
    CUDA_CV --> HYBRID_PREP["Hybrid Decomposition (CPU + CUDA)<br/>13x17 Edge-Aligned SLIC Superpixels (221 regions, 100% pixels)<br/>GPU Region Cost Aggregation + Multi-Mode Candidates"]
    HYBRID_PREP --> QUBO["Overlapping 5x5 Tile Decomposition (12 tiles, 4 color batches)<br/>Exact Binary Fusion-Move QUBO -> Ising H_C + Boundary Fields"]
    QUBO --> SIM["Exact / Classical SA / Ideal Aer / Noisy Aer Validation"]
    QUBO --> QPU["Approach C: Real IBM Quantum QPU (ibm_kingston, 156q)<br/>Transpiled ISA QAOA -> 8 Batched SamplerV2 Jobs (221/221 Regions)"]
    QPU --> REFINE["Bitstring Decoding + Overlap Coordination<br/>CUDA Narrow-Band Subpixel Refinement + GPU 3D Back-Projection"]
    CPU --> EVAL["Unified MRF Energy E(D), GT Accuracy, Depth Error,<br/>Open3D Dense RGB Point Clouds & Discontinuity-Aware Meshes"]
    CUDA --> EVAL
    REFINE --> EVAL
```

---

## Documentation & Reports

- [Technical Report (Full Research Paper)](docs/technical_report.md)
- [Phase 1 — Environment Inspection & Dataset Selection](docs/phase1_environment_and_datasets.md)
- [Phase 2 — Mathematical Formulation & QUBO/QAOA Design](docs/phase2_mathematical_formulation.md)
- [Phase 3 — Classical CPU vs. Native CUDA Validation](docs/phase3_cpu_cuda_validation.md)
- [Phase 4 — QAOA Exact, Ideal & Noisy Simulator Validation](docs/phase4_qaoa_simulator_validation.md)
- [Phase 5A — IBM Hardware Feasibility & Transpilation](docs/phase5_ibm_hardware_feasibility.md)
- [Phase 5B — Actual IBM QPU Execution & Evidence Report (`ibm_kingston`)](docs/phase5_ibm_qpu_report.md)

---

## Installation & Reproduction

### 1. Environment & Dependencies
```powershell
uv venv .venv --system-site-packages
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
```

### 2. Compile Native CUDA Kernels (`sm_86`)
```powershell
powershell -ExecutionPolicy Bypass -File cuda\build_cuda.ps1
```

### 3. Run Automated Tests (13 Tests Including Hardware Evidence Audit)
```powershell
.venv\Scripts\python.exe -m pytest -v
```

### 4. Run Each Pipeline Independently
```powershell
# Phase 1: Environment report & stereo dataset evaluation
.venv\Scripts\python.exe scripts/01_inspect_env.py
.venv\Scripts\python.exe scripts/02_select_datasets.py

# Phase 3: Rectification check + CPU StereoSGBM vs Native CUDA SGM
.venv\Scripts\python.exe scripts/03_run_cpu_cuda.py

# Phase 4: Exact QUBO ladder + Encoding comparison + Full-image Ideal & Noisy Aer QAOA
.venv\Scripts\python.exe scripts/04_validate_qaoa_sim.py

# Phase 5: Local IBM Quantum config (outside repo in ~/.qiskit/qiskit-ibm.json), probe & real QPU run
.venv\Scripts\python.exe scripts/00_configure_ibm_local.py
.venv\Scripts\python.exe scripts/05_ibm_check_and_estimate.py --backend ibm_kingston --run-probe
.venv\Scripts\python.exe scripts/06_run_ibm_qpu.py --scenes Motorcycle --backend ibm_kingston --shots 1024 --rounds 2
.venv\Scripts\python.exe scripts/08_analyze_qpu_evidence.py

# Phase 6: Unified benchmarks, charts, 2D grids, and dense 3D PLY/mesh/WebGL reconstructions
.venv\Scripts\python.exe scripts/07_run_full_benchmark_and_3d.py

# Interactive Open3D 3D Viewer (rotate, zoom, pan)
.venv\Scripts\python.exe scripts/view_3d.py outputs/recon_3d/Motorcycle_Hybrid_IBM_QPU_pointcloud.ply
.venv\Scripts\python.exe scripts/view_3d.py outputs/recon_3d/Motorcycle_Hybrid_IBM_QPU_mesh.ply --mesh
```

---

## Security & Attribution
- IBM Quantum credentials are stored strictly outside this repository (`~/.qiskit/qiskit-ibm.json`) and are **never** hardcoded, printed, committed, or archived in logs or reports.
- **Middlebury 2014:** D. Scharstein et al., GCPR 2014 (`https://vision.middlebury.edu/stereo/data/scenes2014/`).
- **ETH3D:** T. Schöps et al., CVPR 2017 (`https://www.eth3d.net/`).
