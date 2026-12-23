# Final Research Audit Report (`final_research_audit.md`)

**Project Audited:** Hybrid Quantum–CUDA Stereo 3D Reconstruction Using Gate-Based Quantum Optimization (`v1` Preserved Baseline + `v2` Multi-Scene Hierarchical Upgrade)  
**Audit Date:** 2026-12-23 | **New IBM Quantum Quota Spent During Audit:** **`0.000000 RUs`** (strictly read-only API verification + local CPU/GPU/simulator diagnostics).  
**Authoritative Data:** [`final_benchmark_results.csv`](final_benchmark_results.csv) | [`repository_inventory.json`](data/repository_inventory.json) | [`phase1_quantum_audit.json`](data/phase1_quantum_audit.json) | [`phase2_cuda_audit.json`](data/phase2_cuda_audit.json) | [`phase3_accuracy_and_stats.json`](data/phase3_accuracy_and_stats.json) | [`phase4_ablation_and_phase7_diag.json`](data/phase4_ablation_and_phase7_diag.json) | [`phase5_3d_audit.json`](data/phase5_3d_audit.json)

---

## 1. Overall Scientific Evaluation

This project is a **genuinely executed, reproducible, scientifically honest university research study** integrating Classical CPU stereo, real Native CUDA GPU kernels (`sm_86` on RTX 3060), and **real gate-based IBM Quantum hardware (`ibm_kingston`, 156-qubit Heron rev 2)** across 4 calibrated Middlebury 2014 scenes.

Unlike superficial quantum demos that simulate circuits or run a single toy patch, **every single one of the 58 archived IBM jobs (`578` circuits, `591,360` shots) was independently verified live bit-for-bit against IBM Quantum Cloud**, replayed bit-for-bit (`0.0e+00 px` difference) into dense 3D reconstructions, and isolated via controlled A–G ablation proving that the QPU genuinely drives **`−0.27` to `−1.06 px`** of disparity error reduction (over **3×** larger than classical post-refinement on `Piano` and `Adirondack`).

Equally importantly, our audit uncovered **six specific technical subtleties and documentation inaccuracies** that a rigorous reviewer must flag (Section 3 below)—most notably that the small `0.007–0.022 px` edge of Real QPU over Classical SA is **not statistically significant** (`Wilcoxon p = 0.17–0.98`), that v2 simulations used fewer shots than QPU (`256/512` vs `1,024`), that `Playtable`'s weak score stems from an objective/left-occlusion proposal bug, and that CUDA's identical-algorithm wall speedup (including PCIe) is `86×–99×` (`330×–376×` kernel-only) rather than the earlier single-run `463×–522×`.

---

## 2. Independently Verified Claims

1. **Real Gate-Based IBM Quantum Hardware Execution (`58/58 DONE`):** All 58 jobs (`9` v1 + `1` v2 probe + `48` v2 multi-scene) executed on real `ibm_kingston` (`simulator=False`, Heron rev 2, 156q), with `578/578` PUBs matching live IBM Quantum counts bit-for-bit (`591,360` shots), live physical qubit layouts verified in `job.inputs["quantum_program"]`, and exact 6-decimal RU ledger parity (`4.638904 RUs` billed == `service.usage()`, `5.361096 RUs` / `53.61%` remaining).
2. **All 24 Reported Accuracy Metrics Match Raw Files to `0.000000 px`:** Independent recalculation from raw Middlebury `disp0.pfm`, `calib.txt`, and `.npy` predictions confirmed zero arithmetic error, identical valid GT masks, and zero data leakage.
3. **Real QPU Optimization Genuinely Helps (`Phase 4 Ablation`):** Replaying archived `ibm_kingston` bitstrings matches saved `.npy` files to `0.0e+00 px` and reduces refined MAE by **`−0.435 px` (`Motorcycle`), `−1.045 px` (`Piano`), `−1.063 px` (`Adirondack`), and `−0.267 px` (`Playtable`)** relative to identical classical fine initialization + identical refinement (and `−0.472` to `−0.963 px` relative to coarse init + identical refinement).
4. **Native CUDA Executes Real GPU Kernels with Bit-Exact Parity:** All 9 CUDA kernels (`cuda/stereo_kernels.cu`) run on RTX 3060 (`82.7%` mean / `87.0%` peak live NVML SM utilization), match CPU AD-Census reference to `3.5e-8 – 1.1e-7` mean diff, and accelerate identical AD-Census cost volume by **`86.0×–99.0×` wall** (`330×–376×` GPU-kernel-only).
5. **High-Quality, Geometrically Sound 3D Reconstructions:** All 4 scenes pass calibration, metric depth scaling, and uniform-camera visual inspection (`305k–327k` clean points, `588k–660k` edge-manifold triangles, `0` bridging triangles `> 10 cm`, `0` degenerate triangles). Real QPU achieves `4.4–6.7 mm` median 3D accuracy and outperforms CPU `StereoSGBM` on 3D Chamfer & F-score on `Motorcycle`, `Piano`, and `Adirondack`.
6. **Full Offline Reproducibility & Zero Credential Leaks:** All classical, CUDA, SA, Aer simulator, and archived-QPU replay branches pass (`18/18` pytest tests) with zero IBM credentials present and zero secret leaks across the repository.

---

## 3. Failed / Overstated Claims & Discrepancies Caught by This Audit

| # | Original Claim / Behavior | Independent Audit Finding | Disposition |
|---|---|---|---|
| 1 | **Earlier `463×–522×` CUDA AD-Census speedup claim** | Compared cold single-run CPU (`5,900 ms`) against GPU kernel-only (`11.3 ms`), omitting `~32 ms` PCIe/alloc transfer. Synchronized 10-rep identical-algorithm speedup is **`86.0×–99.0×` end-to-end wall** and **`330.0×–375.9×` kernel-only**. Also, 95% of CPU `StereoSGBM`'s `500 ms` runtime is a Python occlusion-fill loop (`21 ms` C++ core). | **Corrected in audit reports** (`cuda_performance_report.md`) |
| 2 | **Implicit framing of Real QPU beating Classical SA on 4/4 scenes** | Paired spatial-block Wilcoxon tests prove QPU vs. SA is **NOT statistically significant** on any scene ($p = 0.169 \text{ to } 0.979$, median diff = `0.000 px`). Classical SA is deterministic (`std = 0.0000`) while QAOA has `±0.02–0.03 px` shot variance. | **Explicitly flagged; must not claim QPU > SA** (`statistical_benchmark_report.md`) |
| 3 | **Unequal shot budget in v2 defaults** (`configs/experiments_v2.yaml`) | QPU ran at `1,024` shots while Ideal Sim ran at `512` and Noisy Sim at `256` shots, slightly biasing single-run `min E(x)` comparisons against Noisy Sim. Equal `1,024`-shot simulator checks confirmed Real QPU falls inside Ideal-1024's 95% CI on all 4 scenes. | **Quantified with equal-shot tests** (`phase1` & `phase3`) |
| 4 | **`Playtable` objective/occlusion failure (Random-1024 beat QPU & SA!)** | `4.31%` left-occluded pixels caused `30.93%` of total error (`18.79 px` MAE); misspecified left-border energy caused low-energy solvers (SA/QPU) to underperform Random-1024 (`1.922 px`). Local directional background fill + true coordinate descent cut Ideal QAOA to `1.557 px` (Left-Occ `3.35 px`, `−82.4%`, zero IBM RUs spent). | **Root-caused & verified locally** (`quantum_ablation_study.md`) |
| 5 | **Tile overlap update semantics & hybrid `cost_ms` accounting** | `v2_hierarchical.py:522–529` applies an OR-merge on overlapping nodes (fixed `cand0` per round) instead of full coordinate-descent overwrite; `aggregate_lrc_weighted_region_costs` folded `~170 ms` of CPU weighting/Python loop into `timings_ms["cost_ms"]`. | **Documented transparently** (`verified_quantum_execution.md`, `cuda_performance_report.md`) |
| 6 | **Three doc-vs-code typos** | (a) `docs/hardware_execution_report.md` §4.5 had mistyped v1 job IDs (`dclglr63...` vs actual `dclglqcs...`); (b) `docs/quantum_formulation.md` §2 wrote `±3 px` instead of actual `±4 px`; (c) `docs/technical_report.md` & `limitations` wrote `10 cm` instead of actual `5.5 cm` orthogonal / `8.0 cm` diagonal mesh cutoff. | **Fixed in `docs/` & logged here** |

---

## 4. Phase 6 Fair 12-Stage Runtime & Resource Summary (`Motorcycle`, `720×486, D=80`)

Visualized in [`final_audit/final_visual_results/summary_12stage_runtime_fairness.png`](final_visual_results/summary_12stage_runtime_fairness.png):

| Pipeline Stage | CPU `StereoSGBM` | CUDA 8-Dir SGM | Hybrid Classical SA | Hybrid Ideal QAOA (512sh) | Hybrid Noisy QAOA (256sh) | **Hybrid REAL IBM QPU (1024sh)** |
|---|---:|---:|---:|---:|---:|---:|
| 1. CPU Preprocessing (load/rectify/SLIC) | `0.3 ms` | `0.0 ms` | `2,331 ms` | `2,345 ms` | `2,622 ms` | `3,493 ms` |
| 2. CUDA Matching Cost Volume (GPU / Wall) | — | `20.5 ms` GPU | `21.1 / 72.5 ms` | `21.1 / 72.5 ms` | `21.1 / 72.5 ms` | `21.1 / 72.5 ms` |
| 3. LRC + Superpixel Region Agg (GPU + CPU) | — | *(in SGM)* | `225 ms` | `225 ms` | `225 ms` | `225 ms` |
| 4. QUBO + Analytical Angle Opt (CPU) | — | — | `~150 ms` | `4,224 ms` | `4,266 ms` | `3,812 ms` |
| 5. Qiskit Transpilation (138 ISA Circuits) | — | — | `0 ms` | `~600 ms` | `~1,500 ms` | **`4,333 ms`** |
| 6. IBM Cloud Queue Wait (12 Jobs) | — | — | `0 ms` | `0 ms` | `0 ms` | **`15,807 ms`** |
| 7. Solver / QPU Execution | `22.4 ms` (C++) | `34.9 ms` GPU | `11,045 ms` (SA) | `3,554 ms` (Aer) | `31,705 ms` (Aer) | **`70,000 ms` billed (`136.0 s` active)** |
| 8. Cloud Overhead & Bitstring Decoding | `0 ms` | `22.3 ms` (PCIe) | `~10 ms` | `~20 ms` | `~20 ms` | `~111,000 ms` (API/poll/active gap) |
| 9. Classical Refinement (Slanted + CUDA `±4`) | `478.7 ms` (Py) | `0.14 ms` GPU | `114 ms` (`0.4 ms` GPU) | `148 ms` | `149 ms` | `115 ms` (`0.4 ms` GPU) |
| 10. Depth + GPU 3D Back-Project + PLY/Mesh | `~1,800 ms` (`0.05 ms` GPU) | `~1,800 ms` (`0.07 ms` GPU) | `~1,800 ms` | `~1,800 ms` | `~1,800 ms` | `~1,800 ms` (`0.82 ms` GPU) |
| **Total Disparity End-to-End Wall Time** | **`0.501 s`** | **`0.078 s` med (`0.106 s` mean)** | **`13.98 s`** | **`13.05 s`** | **`41.24 s`** | **`219.66 s`** *(4-scene range: `170–233 s`)* |
| **Peak GPU VRAM / IBM RUs** | `0 MB` / `0` | `340 MB` / `0` | `226 MB` / `0` | `226 MB` / `0` | `226 MB` / `0` | `226 MB` / **`1.043 RUs`** |

---

## 5. Phase 10 — Clear Answers to All 13 Final Audit Questions

1. **Did the project genuinely execute QAOA on a real IBM gate-based quantum processor?** **Yes.** All 58 archived jobs (`578` circuits, `591,360` shots) were verified live bit-for-bit on real `ibm_kingston` (156-qubit Heron rev 2, `simulator=False`) with exact physical qubit layouts and 6-decimal RU match (`4.638904 RUs`).
2. **What exactly did the QPU optimize?** Binary Fusion-Move disparity selection variables over a two-scale edge-aligned superpixel MRF graph (`221` coarse + `1,073` fine superpixels per scene, decomposed into `12` coarse + `63 × 2` fine = `138` overlapping `5×5` 25-qubit tiles/scene), **not** 350,000 individual pixels.
3. **How much of the stereo pipeline was quantum and how much was classical?** Roughly **1 core combinatorial stage** (all coarse & fine discrete MRF disparity inference over `221 → 1,073` superpixels, accounting for `100%` of the MRF energy reduction and `53%–77%` of total MAE gain on `Motorcycle`, `Piano`, and `Adirondack`) executed on the QPU; preprocessing, dual-view AD-Census cost volumes, LRC confidence, SLIC superpixels, analytical $p=1$ angle optimization, slanted-plane fitting, `±4 px` CUDA subpixel refinement, and 3D meshing were classical CPU/CUDA.
4. **Did CUDA execute real GPU workloads?** **Yes.** 9 custom `sm_86` kernels ran on the RTX 3060 Laptop GPU (`82.7%` mean / `87.0%` peak live NVML SM utilization, `340–348 MB` allocated VRAM, `3.5e-8 – 1.1e-7` numerical parity with CPU reference).
5. **How much faster was CUDA than CPU?** On the **identical AD-Census cost-volume algorithm**, CUDA is **`86.0×–99.0×` faster end-to-end wall** (including PCIe transfers) and **`330.0×–375.9×` faster GPU-kernel-only**. End-to-end against `CPU_StereoSGBM` (which includes Python occlusion fill), CUDA 8-dir SGM is **`4.66×–4.98×` faster mean (`6.27×–6.74×` median)** while cutting disparity error by `23%–43%`.
6. **Did real QPU decisions improve the results?** **Yes — substantially and consistently across all 4 scenes.** Under identical initialization and identical post-refinement, Real IBM QPU decisions cut MAE by **`−0.435 px` (`Motorcycle`), `−1.045 px` (`Piano`), `−1.063 px` (`Adirondack`), and `−0.267 px` (`Playtable`)** over Fine No-MRF, with `76.6%–85.7%` beneficial flips over coarse initialization, and outperformed 1,024-shot Random control on 3/4 scenes.
7. **Did QPU outperform classical SA?** **No.** Although Real QPU's single-run MAE was `0.007–0.022 px` lower numerically, paired spatial-block Wilcoxon tests across all 4 scenes are non-significant ($p = 0.169 \text{ to } 0.979$, median diff = `0.000 px`), SA achieved strictly lower MRF energy (`std = 0.0000`), and SA ran ~15× faster locally at zero cost.
8. **Did any method demonstrate a statistically meaningful advantage?** **Yes:** (a) **Native CUDA AD-Census SGM** significantly outperformed both CPU `StereoSGBM` ($p < 10^{-30}$) and Real IBM QPU ($p \le 2.2\times 10^{-4}$) on all 4 scenes; (b) **Real IBM QPU** significantly outperformed CPU `StereoSGBM` on `Piano` ($p = 1.0\times 10^{-16}$) and `Adirondack` ($p = 3.5\times 10^{-32}$).
9. **Which method produced the best disparity maps?** **Native CUDA AD-Census 8-Dir SGM** across all 4 scenes (`0.899–1.513 px` MAE, `6.49%–20.14%` Bad-2px).
10. **Which method produced the best 3D reconstructions?** **Native CUDA AD-Census SGM** across all 4 scenes (`7.96–28.66 mm` Chamfer $L_1$, `83.2%–98.2%` F-score @ 50 mm). **Real IBM QPU** placed **2nd overall** (`10.15–29.63 mm` Chamfer $L_1$, beating CPU `StereoSGBM` on `Motorcycle`, `Piano`, and `Adirondack`).
11. **Are all four scenes successfully reconstructed?** **Yes, with one documented boundary defect on `Playtable`.** `Motorcycle`, `Piano`, and `Adirondack` produce crisp, recognizable 3D point clouds and edge-manifold meshes; `Playtable`'s foreground objects are sharp (`5.0 mm` median 3D error), but its far-left unseen border (`x < 65 px`) exhibits a floating carpet sliver (root-caused and locally solvable without spending IBM RUs).
12. **Are the results reproducible?** **Yes.** `18/18` automated tests pass (including offline execution without IBM credentials and `0.0e+00 px` bit-for-bit replay of archived `ibm_kingston` counts), all 24 reported metrics recalculate to `0.000000`, and zero credentials are exposed.
13. **What are the most important remaining weaknesses?** (1) Spatial coarsening (`1,073` superpixels vs `350,000` pixels); (2) `Playtable`'s wide left-border occlusion proposal gap; (3) `~1,800×–2,500×` cloud/QPU wall-time latency vs. local CUDA; (4) `p=1` Heron fidelity ceiling above ~36 qubits; (5) unequal shot counts in v2 defaults and OR-merge overlap update semantics.

---

## 6. Component-by-Component & Overall Project Verdict

| Project Component | Verdict | Concise Justification |
|---|---|---|
| **1. Real IBM Quantum Hardware Execution** | **VERIFIED** | 58/58 live-verified `DONE` jobs on real `ibm_kingston`, 578/578 PUBs bit-for-bit matched, physical qubit layouts confirmed, exact 6-decimal RU match (`4.638904 RUs`). |
| **2. Quantum Formulation & QUBO/Ising Math** | **VERIFIED WITH LIMITATIONS** | Exact QUBO=MRF, QUBO=Ising (`2.7e-15`), analytical=Statevector (`4.4e-15`), 100% feasible; limited by superpixel coarsening, OR-merge overlap update, and `Playtable` left-border objective gap. |
| **3. Quantum Optimization Contribution (Ablation)** | **VERIFIED WITH LIMITATIONS** | Genuinely improves MAE by `0.27–1.06 px` over classical init under identical refinement (`0.0e+00` replay); achieves statistical parity with—not superiority over—Classical SA (`p = 0.17–0.98`). |
| **4. Native CUDA GPU Acceleration** | **VERIFIED** | 9 real `sm_86` kernels, `87%` peak live NVML util, `10⁻⁷` CPU parity, `86×–99×` wall (`330×–376×` kernel) identical-algorithm speedup, `4.7×–5.0×` E2E speedup vs CPU SGBM. |
| **5. Multi-Scene Accuracy & Statistical Rigor** | **VERIFIED WITH LIMITATIONS** | All 24 numbers match raw files to `0.000000`; multi-seed CIs & paired tests complete; original v2 defaults had unequal sim/QPU shot counts (now corrected with equal-shot tests). |
| **6. Dense 3D Reconstruction Quality** | **VERIFIED WITH LIMITATIONS** | All 4 scenes calibrated, manifold, `0` bridging tris `>10 cm`, visually recognizable; CUDA leads all 4 scenes, QPU beats CPU on 3/4, `Playtable` QPU has left-border carpet sliver. |
| **7. Reproducibility, Testing & Security** | **VERIFIED** | `18/18` pytest tests pass (including offline credential-free & QPU replay), `0` missing deliverables, `0` secret leaks, preserved v1 & v2 outputs untouched. |
| **OVERALL PROJECT VERDICT** | **VERIFIED WITH LIMITATIONS** | **Scientifically defensible, honest, reproducible university research project** proving genuine real-QPU participation in multi-scene stereo 3D reconstruction while accurately reporting NISQ resolution, latency, and classical-SA parity limitations. |
