# Hybrid Quantum–CUDA Stereo 3D Reconstruction
### A Complete, Scientifically Honest Benchmark of Classical CPU, Native CUDA, and Real IBM Quantum QAOA

---

## Abstract

We design, implement, validate, and benchmark a complete stereo 3D reconstruction system comparing **Classical CPU** (`OpenCV StereoSGBM`), **Native CUDA** (custom `sm_86` AD-Census + 8-direction SGM kernels on an NVIDIA RTX 3060 Laptop GPU), and **Hybrid CUDA + Real IBM Quantum QAOA** (executed across **100% of all 221 edge-aligned superpixels** of Middlebury 2014 `Motorcycle` on a live 156-qubit IBM Heron R2 quantum processor, **`ibm_kingston`**). Our central research question is whether gate-based QAOA on real quantum hardware can genuinely contribute to stereo disparity optimization and how its optimization quality, accuracy, and runtime compare against classical CPU and CUDA baselines.

Our experiments establish three concrete findings:
1. **Real IBM Heron QAOA genuinely optimizes full-image stereo MRF energy:** On `Motorcycle` (`720×486`), executing 24 overlapping 25-qubit Binary Fusion-Move QAOA circuits across 8 conflict-free `SamplerV2` jobs on `ibm_kingston` (`221/221 = 100.0%` region participation, `24,576` verified shots, `28.0 s` billed QPU / `0.3886 RUs`) reduced global stereo MRF energy from `100.38 → 97.48` (**93.9%** of strong multi-start Classical Simulated Annealing's reduction) and yielded **`3.076 px` MAE / `0.1570 m` depth MAE**, matching Ideal Aer (`3.072 px`) and Classical SA (`3.070 px`) within `0.006 px` and producing a clean **288,424-point dense RGB 3D reconstruction**.
2. **Encoding choice is decisive on NISQ hardware:** On real stereo subproblems, Binary Fusion-Move requires **3× fewer qubits, 12× fewer ZZ couplings, and 10.8× fewer 2-qubit gates** than One-Hot ($K=3$) while achieving **100.0% feasible bitstrings** versus only **16.3%–17.3%** for One-Hot under Heron noise.
3. **No practical quantum advantage exists today:** Native CUDA AD-Census 8-direction SGM achieves **`1.136 px` MAE (`6.49%` Bad-2px) in `0.343 s`** (`61×–522×` cost-volume speedup over CPU)—outperforming both CPU (`1.939 px`, `1.311 s`) and Hybrid QPU (`3.076 px`, `71.66 s` wall / `28.0 s` QPU). Because Classical SA, Ideal QAOA, and Real `ibm_kingston` QPU all achieve nearly identical disparity error (`3.070–3.076 px`) on the 221-region graph, the accuracy ceiling of the hybrid approach is governed by **NISQ spatial coarsening**, not QPU optimization failure.

---

## 1. System Architecture & Technology Ownership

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
    QPU --> REFINE["Bitstring Energy Decoding + Overlap Coordination<br/>CUDA Narrow-Band Subpixel Refinement + GPU 3D Back-Projection"]
    CPU --> EVAL["Unified Evaluation & Dense RGB 3D Reconstruction<br/>MAE, Bad-px %, Unified E(D), Depth Error, Open3D PLY/Mesh & WebGL HTML"]
    CUDA --> EVAL
    REFINE --> EVAL
```

---

## 2. Verified Environment & Dataset Selection

- **Local Machine:** Windows 11 Pro 64-bit, Intel Core i7-12700H (14C/20T), 31.69 GiB RAM, **NVIDIA GeForce RTX 3060 Laptop GPU (6,144 MiB VRAM, Compute Capability 8.6)**, `nvcc 13.5.79` + MSVC 2022, Python 3.13.5 (`qiskit 2.6.3`, `qiskit-aer 0.18.4`, `qiskit-ibm-runtime 0.53.0`, `open3d 0.20.0`, `opencv-python 5.0.0`).
- **Quantum Processor:** **IBM Quantum `ibm_kingston`** (156-qubit Heron rev 2, heavy-hex coupling map, 352 edges, native `cz/rz/sx/x`), authenticated solely via `~/.qiskit/qiskit-ibm.json`.
- **Selected Real Stereo Benchmarks** (evaluated out of 9 candidates across Middlebury 2014 and ETH3D, [`outputs/dataset_selection/candidates_contact_sheet.png`](../outputs/dataset_selection/candidates_contact_sheet.png)):
  1. **`Motorcycle-perfect`** (`720×486`, `D=80`, score 89.6/100): Highest texture (`grad=68.5`), crisp mechanical geometry, 97.2% GT, 2.10× depth range (`2.22–4.65 m`). Primary full-image real-QPU benchmark scene.
  2. **`Vintage-perfect`** (`720×476`, `D=192`, score 88.1/100): Widest RGB depth span (`2.56×`, `1.35–3.46 m`), mixed sharp edges and smooth monitors, 97.0% GT.
  3. **`Adirondack-perfect`** (`720×497`, `D=80`, score 64.6/100): Highest GT coverage (**99.4%**), tightest epipolar alignment (**0.14 px**), iconic chair/blanket/books with challenging low-texture areas.
- **Rectification Validation:** Controlled `+2.2°` camera roll + `+4 px` shift on `Motorcycle-imperfect` recovered by Hartley uncalibrated rectification from `5.988 px → 0.284 px` median vertical epipolar residual (**21.1× reduction**).

---

## 3. Unified Optimization Problem & QUBO Formulation

All methods minimize the unified discontinuity-preserving stereo MRF energy:
$$
E(D) = \sum_{p \in \Omega} C(p, D_p) \;+\; \lambda \sum_{(p, q) \in \mathcal{N}_4} w_{pq}\, \min\!\left(|D_p - D_q|,\; \tau_s\right), \qquad w_{pq} = \exp\!\left(-\frac{\|I_L(p) - I_L(q)\|_2}{\sigma_c}\right)
$$
Full derivations of the AD-Census cost volume, superpixel lattice ($13 \times 17 = 221$ regions), Binary Fusion-Move QUBO → Ising mapping, exact closed-form analytical $p=1$ QAOA expectation (verified to $<10^{-10}$ against Qiskit `Statevector`), and 4-color overlapping tile boundary coordination are documented in [`docs/phase2_mathematical_formulation.md`](phase2_mathematical_formulation.md).

### Encoding & Small-Instance Ladder Verification (`Motorcycle`)
- **One-Hot ($K=3$) vs. Binary Fusion-Move ($b=1$) on `2×2` real regions:** One-Hot requires 12 qubits, 48 ZZ couplings, 86 transpiled 2Q gates, and achieves only **17.3% feasible shots** under Heron noise; Fusion-Move requires **4 qubits, 4 ZZ couplings, 8 2Q gates, and 100.0% feasible shots**.
- **9-Qubit Real Stereo Tile (`3×3`):** Exact brute-force (`3.505677`), Classical SA (`3.505677`), Ideal Aer QAOA (`3.505677`, mean `3.5516`), Noisy Aer QAOA (`3.505677`, mean `3.6171`), and **Real IBM `ibm_kingston` QPU (`dclglh4f4m3s73chm82g`: `3.505677`, mean `3.6608`, 49.0% ground-state shots, `0.0373 RUs`)** all recover the exact global optimum (random mean: `4.6494`).

---

## 4. Comprehensive Experimental Comparison

### 4.1 Native CUDA Cost Volume Speedup vs. Pure CPU Reference (Exact `< 1.1e-7` Mean Diff)

| Scene | Resolution (`W×H`, `D`) | CPU AD-Census | CUDA Kernel (`sm_86`) | Speedup |
|---|---|---:|---:|---:|
| Motorcycle | `720×486`, `D=80` | 5,900.5 ms | **11.30 ms** | **522.3×** |
| Adirondack | `720×497`, `D=80` | 5,185.8 ms | **11.19 ms** | **463.3×** |
| Vintage | `720×476`, `D=192` | 11,074.5 ms | **180.88 ms** | **61.2×** |

### 4.2 Complete End-to-End Stereo Comparison Across All 3 Scenes (Including Full-Image Real `ibm_kingston` QPU)

Data sourced directly from [`outputs/benchmarks/full_benchmark_table.csv`](../outputs/benchmarks/full_benchmark_table.csv) and [`outputs/phase5_ibm_qpu/qpu_evidence_audit.json`](../outputs/phase5_ibm_qpu/qpu_evidence_audit.json):

| Scene | Method | Provenance | $E_{\text{reg}}$ (Init→Final) | Disparity MAE | Bad-2px % | Depth MAE | Pixel $E$/px | Total Wall Time | QPU / GPU Detail |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Motorcycle** | CPU StereoSGBM | CPU | — | 1.939 px | 10.90% | 0.1123 m | 0.3393 | 1.311 s | CPU only |
| **Motorcycle** | **CUDA AD-Census SGM** | **RTX 3060 GPU** | — | **1.136 px** | **6.49%** | **0.0689 m** | **0.3198** | **0.343 s** | `290.5 ms` GPU, `340 MB` VRAM |
| **Motorcycle** | Hybrid CUDA + Classical SA | GPU + CPU SA | `100.38 → 97.29` | 3.070 px | 22.22% | 0.1568 m | 0.3706 | 4.904 s | Same 24 QUBOs (221/221) |
| **Motorcycle** | Hybrid CUDA + QAOA Ideal Sim | GPU + Aer MPS | `100.38 → 97.33` | 3.072 px | 22.43% | 0.1569 m | 0.3707 | 5.472 s | Ideal simulator (221/221) |
| **Motorcycle** | Hybrid CUDA + QAOA Noisy Sim | GPU + Aer Heron | `100.38 → 97.32` | 3.051 px | 22.26% | 0.1563 m | 0.3704 | 21.250 s | Noisy simulator (221/221) |
| **Motorcycle** | **Hybrid CUDA + IBM QPU** | **GPU + `ibm_kingston`** | **`100.38 → 97.48`** | **3.076 px** | **22.54%** | **0.1570 m** | **0.3711** | **71.661 s** | **221/221 REAL QPU, `28.0 s` (`0.3886 RU`), 8 DONE jobs** |
| **Vintage** | CPU StereoSGBM | CPU | — | 5.852 px | 40.98% | 0.1854 m | 0.3824 | 1.075 s | CPU only |
| **Vintage** | **CUDA AD-Census SGM** | **RTX 3060 GPU** | — | **1.942 px** | **19.18%** | **0.0579 m** | **0.3114** | **0.464 s** | `372.0 ms` GPU, `772 MB` VRAM |
| **Vintage** | Hybrid CUDA + Classical SA | GPU + CPU SA | `103.24 → 94.66` | 4.560 px | 46.12% | 0.1011 m | 0.3680 | 5.120 s | Same 24 QUBOs (221/221) |
| **Vintage** | Hybrid CUDA + QAOA Ideal Sim | GPU + Aer MPS | `103.24 → 95.13` | 4.552 px | 47.00% | 0.1013 m | 0.3698 | 6.860 s | Ideal simulator (221/221) |
| **Vintage** | Hybrid CUDA + QAOA Noisy Sim | GPU + Aer Heron | `103.24 → 95.58` | 5.360 px | 46.56% | 0.1076 m | 0.3730 | 34.210 s | Noisy simulator (221/221) |
| **Adirondack** | CPU StereoSGBM | CPU | — | 2.643 px | 14.62% | 0.0827 m | 0.3853 | 1.119 s | CPU only |
| **Adirondack** | **CUDA AD-Census SGM** | **RTX 3060 GPU** | — | **1.513 px** | **7.88%** | **0.0432 m** | **0.3642** | **0.339 s** | `275.2 ms` GPU, `348 MB` VRAM |
| **Adirondack** | Hybrid CUDA + Classical SA | GPU + CPU SA | `104.82 → 99.20` | 2.612 px | 20.14% | 0.0752 m | 0.3948 | 10.750 s | Same 24 QUBOs (221/221) |
| **Adirondack** | Hybrid CUDA + QAOA Ideal Sim | GPU + Aer MPS | `104.82 → 99.52` | 2.596 px | 19.99% | 0.0748 m | 0.3955 | 5.710 s | Ideal simulator (221/221) |
| **Adirondack** | Hybrid CUDA + QAOA Noisy Sim | GPU + Aer Heron | `104.82 → 99.47` | 2.441 px | 19.68% | 0.0703 m | 0.3947 | 33.270 s | Noisy simulator (221/221) |

*(Real IBM QPU execution was run on the full `Motorcycle` scene plus the 9-qubit probe, consuming `0.425919 RUs` / `31.0 s` out of `10.0 RUs` / `600 s`, leaving `9.574081 RUs` / `569 s` preserved. Simulator rows for `Vintage` and `Adirondack` are explicitly labeled as Aer simulators.)*

---

## 5. Dense RGB 3D Reconstruction Quality

All 3D point clouds and discontinuity-aware surface meshes (`outputs/recon_3d/`) are generated using native CUDA back-projection (`0.06–0.82 ms`), flying-pixel edge masking, Open3D statistical outlier filtering, and strict edge-length-gated 2.5D organized triangulation (never inventing occluded geometry):

| Scene | Reconstruction Method | Clean 3D Points | Mesh Triangles | Multi-Angle Render | Interactive WebGL |
|---|---|---:|---:|---|---|
| **Motorcycle** | CUDA AD-Census SGM | 317,365 | 615,966 | [`Motorcycle_CUDA_3d_views.png`](../outputs/recon_3d/Motorcycle_CUDA_3d_views.png) | `Motorcycle_CUDA_interactive_3d.html` |
| **Motorcycle** | **Real IBM QPU (`ibm_kingston`)** | **288,424** | **536,745** | [`Motorcycle_Hybrid_IBM_QPU_3d_views.png`](../outputs/recon_3d/Motorcycle_Hybrid_IBM_QPU_3d_views.png) | `Motorcycle_Hybrid_IBM_QPU_interactive_3d.html` |
| **Vintage** | CUDA AD-Census SGM | 318,368 | 623,245 | [`Vintage_CUDA_3d_views.png`](../outputs/recon_3d/Vintage_CUDA_3d_views.png) | `Vintage_CUDA_interactive_3d.html` |
| **Adirondack** | CUDA AD-Census SGM | 327,037 | 649,129 | [`Adirondack_CUDA_3d_views.png`](../outputs/recon_3d/Adirondack_CUDA_3d_views.png) | `Adirondack_CUDA_interactive_3d.html` |

---

## 6. Conclusions & Answer to the Central Research Question

**Can QAOA running on a real IBM quantum processor contribute to stereo disparity optimization?**
**Yes — demonstrably and measurably.** With a hardware-aware Binary Fusion-Move formulation (`25` logical qubits, mean ISA 2Q depth `20.1` on `ibm_kingston`), real IBM Heron R2 hardware achieves **100% full-image region coverage (`221/221`)**, **100% feasible bitstrings**, exact ground-state recovery on 9-qubit subproblems, and **93.9% of Classical Simulated Annealing's global MRF energy reduction** across 24 real 25-qubit tiles, producing a dense, recognizable 288k-point RGB 3D reconstruction of `Motorcycle` using just **4.26%** of IBM's free monthly Open Plan quota (`0.4259 RUs`).

**How does it compare against classical CPU and CUDA approaches?**
- **Accuracy & Speed Winner:** **Native CUDA AD-Census SGM** dominates decisively (`1.14–1.94 px` MAE in `0.34–0.46 s` on an RTX 3060 Laptop GPU), with **61×–522×** cost-volume speedup over CPU.
- **Quantum Bottleneck Diagnosis:** Real IBM QPU optimization quality matches classical SA and ideal Aer within `0.006 px` on the 221-region graph (`3.076 px` vs `3.070 px`), proving that **current NISQ hardware noise is no longer the sole barrier** for shallow depth-1 Fusion-Move circuits—instead, **spatial resolution limits (221 superpixels vs 350,000 pixels)** and **cloud/queue roundtrip latency (`71.7 s` vs `0.34 s` CUDA)** prevent practical quantum advantage today. Scaling quantum stereo to competitive pixel-level accuracy will require either orders-of-magnitude higher logical qubit counts with fast co-located QPU-GPU interconnects or multi-scale coarse-to-fine quantum subproblems targeting specifically non-submodular global MRF ambiguities.
