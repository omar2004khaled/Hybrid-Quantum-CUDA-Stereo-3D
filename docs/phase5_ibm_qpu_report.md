# Phase 5 Report — Actual IBM Quantum Hardware Execution & Evidence (`ibm_kingston`)

## 1. Live IBM Quantum Account, Backends & Quota Verification

Authenticated strictly via locally saved credentials (`~/.qiskit/qiskit-ibm.json`, `channel="ibm_quantum_platform"`, zero credentials in repository or logs) on **2026-12-22 UTC**:

| Property | Verified Live Value |
|---|---|
| IBM Quantum Instance | `open-instance` (Open Plan) |
| Available Operational Heron R2 QPUs | `ibm_kingston` (156q, active, **0 pending jobs**), `ibm_fez` (156q, active, 1 pending job) |
| Selected Target Backend | **`ibm_kingston`** (156 physical qubits, Heron rev 2, heavy-hex topology, 352 coupling edges, native `cz, rz, sx, x`) |
| Monthly Allocation Before Phase 5 | `600 s` (`10.000000 RUs`), `0` consumed |
| **Total Consumed (9q Probe + Full Motorcycle)** | **`31.0 s`** (**`0.425919 RUs`** = **4.26%** of monthly budget) |
| **Verified Remaining Monthly Quota After Phase 5** | **`569 s`** (**`9.574081 RUs`** = **95.74%** preserved) |

---

## 2. Step 2 — Hardware Preflight & 9-Qubit Verification Probe

Before submitting the full 221-region stereo workload, we transpiled all 12 × 25-qubit `Motorcycle` circuits onto `ibm_kingston`'s real ISA (`optimization_level=3`: mean depth `82.8`, mean 2Q CZ depth `27.8`, mean CZ gates `122.1`) and executed a tiny 1-tile 9-qubit real stereo probe (`3×3` center motorcycle superpixels, 512 shots, XY4 dynamical decoupling):

- **Job ID:** `dclglh4f4m3s73chm82g` | **Backend:** `ibm_kingston` | **Status:** `DONE` (`512/512` shots verified)
- **ISA Circuit:** 9 logical qubits, ISA depth `56`, 2Q CZ depth `17`, `43` CZ gates (`97 sx`, `77 rz`, `43 cz`, `9 measure`)
- **Resource Usage:** `3.0 s` billed QPU time = **`0.037275 RUs`** (`7.13 s` total roundtrip wall time)

| Solver (Exact Same 9-Qubit Real Stereo QUBO) | Best QUBO Energy | Mean Sampled Energy | Ground-State Recovery |
|---|---:|---:|---|
| Random Uniform Guessing ($2^9 = 512$ states) | — | `4.649372` | 0.20% expected |
| Exact Brute-Force Global Optimum | **`3.505677`** | — | Exact Reference |
| Ideal QAOA Simulator ($p=1$, Aer) | **`3.505677`** | `3.551605` | Exact Optimum Hit |
| Noisy QAOA Simulator ($p=1$, Heron Model) | **`3.505677`** | `3.617054` | Exact Optimum Hit |
| **REAL IBM QPU `ibm_kingston` (`dclglh4f4m3s73chm82g`)** | **`3.505677`** | **`3.660777`** | **Exact Optimum Hit (`251/512 = 49.0%` shots — 250× over random!)** |

---

## 3. Step 3 — Full-Image Real-QPU Execution on `Motorcycle` (221/221 Regions = 100.0%)

Every single one of the **221 edge-aligned SLIC superpixels** covering **100% of the `720×486` Motorcycle image** was executed directly on **`ibm_kingston`** across **12 overlapping `5×5` (25-qubit) tiles × 2 Fusion-Move rounds = 24 circuits** submitted in **8 conflict-free color-batched `SamplerV2` jobs** (`1,024` shots/circuit = **`24,576` verified real quantum shots**, XY4 dynamical decoupling enabled, **zero simulator or classical fallbacks**).

### Hardware Job Provenance Log (`outputs/ibm_qpu_logs/jobs/`)

| Round | Color Batch | IBM Job ID | Backend | Status | Circuits (25q) | Shots Verified | Mean ISA Depth | Mean 2Q Depth | Mean CZ Gates | Billed QPU (s) | Actual RUs | Wall Roundtrip (s) |
|---:|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 0 | `dclglqcs3rfc73bdndi0` | `ibm_kingston` | `DONE` | 4 | 4,096 / 4,096 | 81.5 | 26.5 | 121.0 | 4.0 | 0.053153 | 8.51 |
| 1 | 1 | `dclglshkg2os73enqmq0` | `ibm_kingston` | `DONE` | 4 | 4,096 / 4,096 | 86.2 | 28.0 | 119.5 | 4.0 | 0.053163 | 8.16 |
| 1 | 2 | `dclglupkg2os73enqmt0` | `ibm_kingston` | `DONE` | 2 | 2,048 / 2,048 | 74.5 | 23.5 | 110.0 | 3.0 | 0.044064 | 7.10 |
| 1 | 3 | `dclgm0kf4m3s73chm8k0` | `ibm_kingston` | `DONE` | 2 | 2,048 / 2,048 | 81.5 | 27.0 | 114.5 | 3.0 | 0.044076 | 7.04 |
| 2 | 0 | `dclgm3cs3rfc73bdndtg` | `ibm_kingston` | `DONE` | 4 | 4,096 / 4,096 | 36.2 | 8.8 | 25.8 | 4.0 | 0.053031 | 8.17 |
| 2 | 1 | `dclgm5kf4m3s73chm8pg` | `ibm_kingston` | `DONE` | 4 | 4,096 / 4,096 | 50.2 | 14.5 | 40.8 | 4.0 | 0.053070 | 7.99 |
| 2 | 2 | `dclgm7pkg2os73enqn6g` | `ibm_kingston` | `DONE` | 2 | 2,048 / 2,048 | 53.0 | 15.0 | 50.0 | 3.0 | 0.044034 | 7.34 |
| 2 | 3 | `dclgm9sf4m3s73chm8ug` | `ibm_kingston` | `DONE` | 2 | 2,048 / 2,048 | 66.0 | 20.0 | 67.5 | 3.0 | 0.044053 | 6.97 |
| **Total** | **8 batches** | **8 / 8 DONE (0 failed)** | **`ibm_kingston`** | **100% DONE** | **24** | **24,576 / 24,576** | **65.3** | **20.1** | **79.7** | **28.0 s** | **0.388644 RU** | **61.28 s** |

### Strict Coverage Verification (`outputs/phase5_ibm_qpu/qpu_evidence_audit.json`)
- **Round 1 regions verified on `ibm_kingston`:** `221 / 221` (100.0%)
- **Round 2 regions verified on `ibm_kingston`:** `221 / 221` (100.0%)
- **Failed jobs / failed regions / fallback regions:** **`0` / `0` / `0`**
- **Hardware energy fidelity:** Across all 24 real 25-qubit circuits, real `ibm_kingston` mean sampled QUBO energy exceeded the ideal noiseless analytical $p=1$ expectation by only **`+0.1192`** on average.

---

## 4. Step 4 — Complete 6-Way Validation & Comparison (`Motorcycle`, `720×486`, `D=80`)

All methods evaluated on the **identical rectified stereo pair**, **identical disparity range**, **identical unified MRF energy $E(D)$**, and **identical Middlebury 2014 structured-light ground truth**. The four Hybrid solvers optimize the **exact same 221-region superpixel graph and 24 Fusion-Move QUBOs**:

| Method | Execution Hardware | Region Coverage | Region MRF Energy $E_{\text{reg}}$ (Init → Final) | Raw Superpixel MAE | Final Disparity MAE | Bad-2px % | Depth MAE (m) | Unified Pixel Energy / px | Total Wall Time | Optimization / Billed QPU Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **CPU StereoSGBM** | Intel i7-12700H (CPU) | Pixel-level | — | — | 1.939 px | 10.90% | 0.1123 m | 0.3393 | 1.311 s | 0.049 s CPU |
| **CUDA AD-Census SGM** | RTX 3060 Laptop GPU | Pixel-level | — | — | **1.136 px** | **6.49%** | **0.0689 m** | **0.3198** | **0.343 s** | **0.150 s GPU** (`340 MB` VRAM) |
| **Hybrid CUDA + Classical SA** | RTX 3060 + CPU SA | 221/221 (SA) | `100.38 → 97.29` (`−3.09`) | 3.809 px | 3.070 px | 22.22% | 0.1568 m | 0.3706 | 4.904 s | 3.602 s CPU SA |
| **Hybrid CUDA + QAOA Ideal Sim** | RTX 3060 + Aer MPS | 221/221 (Ideal Sim) | `100.38 → 97.33` (`−3.04`) | 3.814 px | 3.072 px | 22.43% | 0.1569 m | 0.3707 | 5.472 s | 1.643 s Aer MPS |
| **Hybrid CUDA + QAOA Noisy Sim** | RTX 3060 + Aer Heron | 221/221 (Noisy Sim) | `100.38 → 97.32` (`−3.05`) | 3.791 px | 3.051 px | 22.26% | 0.1563 m | 0.3704 | 21.250 s | 18.357 s Aer Noisy |
| **Hybrid CUDA + REAL IBM QPU** | **RTX 3060 + `ibm_kingston`** | **221/221 (100% REAL QPU)** | **`100.38 → 97.48` (`−2.90`)** | **3.811 px** | **3.076 px** | **22.54%** | **0.1570 m** | **0.3711** | **71.661 s** | **28.0 s QPU (`0.3886 RU`)** + 33.3 s cloud/queue + 3.9 s transpile |

### Separated Timing Breakdown for Real IBM QPU Pipeline (`71.66 s` Total Wall Time)
- **CUDA Cost Volume + Region Aggregation:** `0.02 s` (`16 ms`)
- **CPU Superpixel Lattice & QUBO Construction:** `0.15 s`
- **Classical Analytical $p=1$ Angle Optimization (24 circuits):** `0.73 s`
- **Qiskit Transpilation to `ibm_kingston` ISA (24 circuits):** `3.91 s`
- **Actual IBM QPU Execution (billed across 8 jobs):** **`28.00 s`** (`0.388644 RUs`)
- **Cloud API / Queue Roundtrip Overhead:** `33.28 s`
- **Bitstring Decoding + CUDA Narrow-Band Refinement & Postprocessing:** `0.04 s`
- **Service Init / Archival I/O:** `~5.5 s`

---

## 5. Step 5 — 3D Reconstruction Outputs & Honest Scientific Findings

### Generated Real-QPU Visual & 3D Deliverables
- **QPU Disparity & Depth Maps:** [`outputs/benchmarks/Motorcycle_IBM_QPU_disparity_and_depth.png`](../outputs/benchmarks/Motorcycle_IBM_QPU_disparity_and_depth.png)
- **5-Way Visual Comparison Grid:** [`outputs/benchmarks/Motorcycle_full_comparison.png`](../outputs/benchmarks/Motorcycle_full_comparison.png)
- **Real-QPU Dense RGB 3D Point Cloud:** `outputs/recon_3d/Motorcycle_Hybrid_IBM_QPU_pointcloud.ply` (**288,424 clean RGB 3D points**, GPU back-projection `0.82 ms`)
- **Real-QPU Discontinuity-Aware 3D Mesh:** `outputs/recon_3d/Motorcycle_Hybrid_IBM_QPU_mesh.ply` (**536,745 triangles**, zero hallucinated occlusion bridges)
- **Multi-Angle 3D Renders:** [`outputs/recon_3d/Motorcycle_Hybrid_IBM_QPU_3d_views.png`](../outputs/recon_3d/Motorcycle_Hybrid_IBM_QPU_3d_views.png)
- **Interactive WebGL 3D Viewer:** `outputs/recon_3d/Motorcycle_Hybrid_IBM_QPU_interactive_3d.html` (and local Open3D viewer `scripts/view_3d.py`)

### Scientifically Honest Conclusions
1. **QAOA on Real IBM Hardware Genuinely Contributes to Stereo Optimization:** Running 25-qubit Fusion-Move QAOA circuits across **100% of all 221 superpixels** on `ibm_kingston` successfully lowered the global stereo MRF energy from `100.38 → 97.48` — capturing **93.9% of strong multi-start Classical Simulated Annealing's energy reduction** and achieving **`3.076 px` MAE / `0.1570 m` depth MAE**, nearly indistinguishable from the ideal simulator (`3.072 px` / `0.1569 m`) and Classical SA (`3.070 px` / `0.1568 m`) on the exact same QUBO problem!
2. **No Quantum Advantage Today — Classical CUDA Remains Decisively Superior:** Native CUDA AD-Census 8-direction SGM achieves **`1.136 px` MAE (`6.49%` Bad-2px, `0.0689 m` depth MAE) in `0.343 s`** — **209× faster wall time** (and **82× faster than raw billed QPU time**) with **2.7× lower disparity error** than the 221-region Hybrid QPU pipeline.
3. **Why the Gap Exists (Structural Insight):** Because `Hybrid_CUDA_ClassicalSA` (`3.070 px`), `Hybrid_CUDA_QAOA_IdealSim` (`3.072 px`), and `Hybrid_IBM_QPU_ibm_kingston` (`3.076 px`) all land within **0.006 px** of each other, the accuracy gap vs. pixel-level CUDA SGM (`1.136 px`) is **NOT** caused by IBM Heron hardware noise—it is caused by **coarse 221-superpixel spatial discretization** forced by current NISQ qubit counts and cloud job latency.
