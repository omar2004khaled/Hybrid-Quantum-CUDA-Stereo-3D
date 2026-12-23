# Quantum Stereo Optimization Formulation (`quantum_formulation.md`)

## 1. Unified Stereo Energy Functional

All classical and quantum methods optimize a common discontinuity-preserving Markov Random Field (MRF) objective over rectified stereo pair $(I_L, I_R)$ and discrete disparity range $\mathcal{D} = \{0, \dots, D_{\max}-1\}$:

$$
E(D) = \sum_{p \in \Omega} C(p, D_p) \;+\; \lambda \sum_{(p, q) \in \mathcal{N}_4} w_{pq}\, \rho(D_p - D_q)
$$

- **Matching Cost $C(p, d)$ (CUDA AD-Census + Horizontal Gradient):**
  Combines RGB Absolute Difference, $9\times 7$ 62-bit Census Hamming distance (`__popcll`), and horizontal Sobel gradient difference via Mei's exponential normalization $\rho_{\text{exp}}(c, \tau) = 1 - \exp(-c/\tau)$, aggregated with separable edge-aware bilateral filtering on RTX 3060 (`cuda/stereo_kernels.cu`).
- **Edge-Aware Spatial Weight:** $w_{pq} = \exp(-\|I_L(p) - I_L(q)\|_2 / \sigma_c)$ reduces smoothness penalties across object silhouettes while strongly regularizing flat interiors.
- **Robust Smoothness Penalty $\rho(\Delta)$:** Evaluated both Truncated Linear $\rho_{\text{TL}}(\Delta) = \min(|\Delta|, \tau_s)$ and **Truncated Huber** $\rho_{\text{H}}(\Delta) = \min\!\left(\frac{\Delta^2}{2\delta}\mathbf{1}_{|\Delta|\le \delta} + (|\Delta| - \frac{\delta}{2})\mathbf{1}_{|\Delta|>\delta},\; \tau_s\right)$ ($\delta = 2.0$, $\tau_s = 10.0$). Truncated Huber provides smoother sub-2-pixel gradients on slanted surfaces while preserving sharp jumps at depth discontinuities.

---

## 2. Why v1 Was Coarse & How v2 Solves the Resolution Bottleneck

Our forensic audit of v1 (`docs/forensic_audit_report.md`) proved that Real IBM `ibm_kingston` QPU matched Classical SA and Ideal QAOA within `0.006 px` (`3.076 px` vs. `3.070 px`) on the 221-superpixel graph—demonstrating that the gap against dense CUDA SGM (`1.136 px`) came from **coarse spatial discretization (221 superpixels ≈ 1,583 px/region)** and **missing Left-Right Consistency (LRC) occlusion confidence**, not from quantum optimization failure.

### Upgraded v2 Architecture: Hierarchical Coarse-to-Fine Confidence-Weighted QAOA

1. **Dual-View Local CUDA LRC Confidence ($u_r \in [0.15, 1.0]$):**
   CUDA computes both left-to-right $C_L$ and right-to-left $C_R$ local cost volumes (`21.5 ms` total on RTX 3060; strictly local, **never** using SGM!). Comparing raw local Winner-Takes-All disparities $d_L, d_R$ identifies occluded pixels ($|d_L(x) - d_R(x - d_L)| > 2$). Each region $r$ receives an LRC-weighted cost profile $\bar{C}_r(d)$ (with out-of-bounds $x < d$ neutralized) and a unary reliability weight $u_r = \text{clip}(0.15 + 0.85 \cdot \text{lrc\_frac}_r, 0.15, 1.0)$:
   $$
   E_{\text{MRF}}(D_R) = \sum_{r=0}^{N_R - 1} u_r \, \bar{C}_r(D_r) \;+\; \lambda_{\text{reg}} \sum_{(r, s) \in \mathcal{E}_4} w_{rs} \, \rho_{\text{H}}(D_r - D_s)
   $$
   At occluded regions ($u_r \approx 0.15$), the QAOA smoothness coupling cleanly propagates consistent neighboring background depths.

2. **Two-Scale Coarse-to-Fine Edge-Aligned Superpixel Hierarchy:**
   - **Scale 1 (Coarse Global Context — `13 × 17 = 221` SLIC superpixels, 12 overlapping `5×5` 25-qubit tiles, 1 Fusion-Move round):** Wide receptive field resolves large textureless walls and broad occlusions.
   - **Scale 2 (Fine High-Resolution Detail — `25 × 33 = 825` or `29 × 37 = 1,073` SLIC superpixels, overlapping `5×5` 25-qubit tiles, 2 Fusion-Move rounds):**
     - *Fine Round 1 (Coarse-vs-Fine Quantum Detail Fusion):* $d_r^{(0)}$ = projected Coarse QAOA depth layer; $d_r^{(1)}$ = fine-scale LRC-weighted local CUDA mode. QAOA globally selects sharp thin structures (spokes, handlebars, slats, toys) while keeping coarse smoothness on low-texture surfaces!
     - *Fine Round 2 (Confidence-Guided Smoothness Propagation):* $d_r^{(0)}$ = Fine Round-1 QAOA output; $d_r^{(1)}$ = multi-hop color-and-confidence-weighted neighbor consensus.

3. **Exact Binary Fusion-Move QUBO → Ising Mapping (Zero Penalty, 100% Feasible):**
   Each region variable $x_r \in \{0, 1\}$ chooses between $(d_r^{(0)}, d_r^{(1)})$. For every adjacent pair $(r, s)$ with $E_{ab} = \lambda_{\text{reg}} w_{rs} \rho_{\text{H}}(d_r^{(a)} - d_s^{(b)})$:
   $$
   E_{rs}(x_r, x_s) = E_{00} + (E_{10} - E_{00}) x_r + (E_{01} - E_{00}) x_s + \underbrace{(E_{11} - E_{10} - E_{01} + E_{00})}_{Q_{rs}} x_r x_s
   $$
   Exterior tile neighbors $v \notin T$ inject exact boundary fields $\Delta q_u = \lambda_{\text{reg}} \sum_{v \notin T} w_{uv}[\rho_{\text{H}}(d_u^{(1)} - D_v) - \rho_{\text{H}}(d_u^{(0)} - D_v)]$.
   Substitution $x_r = (1 - Z_r)/2$ yields exact Ising Hamiltonian $H_C = E_0 I + \sum_i h_i Z_i + \sum_{(i,j)} J_{ij} Z_i Z_j$ (verified to `< 1e-10` in `tests/test_v2_hierarchical.py`).
   - **Encoding Proof (`2×2` real tile):** One-Hot ($K=3$) uses 12 qubits, 48 ZZ edges, 86 2Q gates, and suffers **82.7% infeasible shots** under Heron noise (`17.3%` feasible); Binary Fusion-Move uses **4 qubits, 4 ZZ edges, 8 2Q gates, and 100.0% feasible shots**.

4. **Analytical $p=1$ QAOA Angle Selection & 4-Color Batched Hardware Execution:**
   Optimal $(\gamma^*, \beta^*)$ are computed classically in milliseconds via the closed-form $O(|E|)$ analytical expectation formula (Ozaeta et al. 2022, verified to `< 1e-10` vs. Qiskit `Statevector`). Overlapping tiles are partitioned into **4 conflict-free color batches** (`(tile_row % 2, tile_col % 2)`), so every full-image sweep across 825–1,073 fine regions requires **only 4 batched `SamplerV2` jobs per round**!

5. **Consistent Surface Recovery (Applied Identically Across All Hybrid Solvers):**
   Local ridge-regularized slanted planes $d(x, y) = D_r^* + a_r(x - \bar{x}_r) + b_r(y - \bar{y}_r)$ anchored strictly to same-surface QAOA neighbors ($|D_s^* - D_r^*| \le 4.5$ px, $w_{rs} \ge 0.22$), followed by narrow-band CUDA subpixel matching ($\pm 4$ px in selected v2 `F8`, vs. $\pm 3$ px in Phase 3 ablation) + edge-preserving joint bilateral polish. Both **raw discrete superpixel metrics** and **refined metrics** are always reported.

---

## 3. Empirical Hardware Scaling & Formulation Benchmark Results (`Motorcycle`)

### 3.1 Tile Qubit Size & Circuit Depth Study (`FakeKingston` 156q Heron R2 ISA + Heron Noisy Aer)

| Tile Config | Fine Grid | Tiles / Round | Qubits | ISA Depth | ISA 2Q Depth | Mean CZ Gates | Retained Gain (Ideal) | Retained Gain (Heron Noisy) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`5×5` ($p=1$)** | `25×33 = 825` | 48 (4 batches) | **25** | **100.0** | **32.7** | **150.0** | 82.8% | **88.2%** |
| **`6×6` ($p=1$)** | `26×31 = 806` | 30 (4 batches) | **36** | 127.0 | 44.0 | 230.0 | **100.0%** | **100.0%** |
| `6×6` ($p=2$, ramp) | `26×31 = 806` | 30 (4 batches) | 36 | 228.3 | 80.0 | 460.0 | -85.0% | -192.0% *(fails)* |
| `7×7` ($p=1$) | `25×31 = 775` | 20 (4 batches) | 49 | 150.0 | 52.7 | 335.3 | 76.0% | 52.9% |
| `7×8` ($p=1$) | `25×36 = 900` | 20 (4 batches) | 56 | 123.3 | 43.0 | 394.7 | 67.7% | **21.0%** *(decoherence)* |

**Design Decision:** Keep **`5×5` (25-qubit), $p=1$** tiles! They stay well inside Heron R2's high-fidelity regime (`2Q depth ~25–33`, `~120–150 CZ` gates, `88.2%` noisy gain retention), execute in only **4 batched `SamplerV2` jobs per round** regardless of fine grid size, and avoid the severe noise/shot degradation observed at 49–56 qubits and depth $p=2$.

### 3.2 Systematic Formulation Ablation on `Motorcycle` (`outputs/v2_formulation_study/formulation_ablation.csv`)

| Formulation | Fine Regions | Circuits | Solver | Raw MAE | Final MAE | Bad-2px % | Depth MAE | Pixel $E$/px |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `F0_v1_Baseline_221` | 221 | 24 | QAOA Ideal | 3.77 px | 3.03 px | 21.75% | 0.1555 m | 0.3697 |
| `F1_Coarse221_LRC_Planes` | 221 | 24 | QAOA Ideal | 3.69 px | 3.00 px | 22.78% | 0.1520 m | 0.3779 |
| `F2_Fine546_36q_Single` | 546 | 40 | QAOA Ideal | 3.05 px | 2.50 px | 15.93% | 0.1376 m | 0.3472 |
| `F3_Fine806_36q_Single` | 806 | 60 | QAOA Ideal | 2.56 px | 2.10 px | 13.76% | 0.1093 m | 0.3388 |
| `F4a_Hier_221to825_25q` | 825 | 108 | QAOA Ideal | 2.48 px | 2.02 px | 14.50% | 0.1052 m | 0.3404 |
| `F4b_Hier_221to806_36q` | 806 | 72 | QAOA Ideal | 2.67 px | 2.18 px | 15.34% | 0.1131 m | 0.3425 |
| `F5_Hier_221to775_49q` | 775 | 52 | QAOA Ideal | 2.66 px | 2.16 px | 15.50% | 0.1147 m | 0.3430 |
| `F6_Hier_221to900_56q` | 900 | 52 | QAOA Ideal | 2.65 px | 2.16 px | 15.23% | 0.1125 m | 0.3416 |
| `F7_Hier_221to825_25q_Huber` | 825 | 108 | Classical SA | 2.39 px | 1.94 px | 14.57% | 0.1022 m | 0.3410 |
| `F7_Hier_221to825_25q_Huber` | 825 | 108 | QAOA Ideal | 2.39 px | 1.95 px | 13.70% | 0.1024 m | 0.3388 |
| `F8_Hier_221to1073_25q_Huber` ($\pm 3$ px) | **1,073** | **138** | Classical SA | 2.30 px | 1.93 px | 13.24% | 0.1009 m | 0.3351 |
| `F8_Hier_221to1073_25q_Huber` ($\pm 3$ px) | **1,073** | **138** | QAOA Ideal | **2.23 px** | **1.86 px** | **12.35%** | **0.0982 m** | **0.3346** |
| **`F8_Hier_221to1073_25q_Huber` (Selected v2)** | **1,073** | **138** | **Classical SA** | 2.30 px | 1.90 px | 12.63% | 0.1000 m | 0.3315 |
| **`F8_Hier_221to1073_25q_Huber` (Selected v2)** | **1,073** | **138** | **QAOA Ideal** | **2.23 px** | **1.84 px** | **11.82%** | **0.0974 m** | **0.3312** |

*(Reference: OpenCV CPU `StereoSGBM` achieves `1.939 px` MAE, `10.90%` Bad-2px, `0.1123 m` Depth MAE, `0.3393/px` energy — our selected v2 formulation **`F8_Hier_221to1073_25q_Huber`** slashes v1 MAE by **40%**, cuts Bad-2px nearly in half, and **beats OpenCV CPU `StereoSGBM` on Disparity MAE, Metric Depth MAE, Boundary MAE, and Unified MRF Energy** while using strictly 25-qubit high-fidelity tiles in only 12 batched `SamplerV2` jobs per scene!)*

---

## 4. Live `ibm_kingston` Hardware Verification of Winning Formulation (`F8`)

Executing `F8_Hier_221to1073_25q_Huber` live across **all 4 selected Middlebury 2014 scenes** on `ibm_kingston` (`48/48 DONE` jobs, `552` × 25-qubit circuits, `565,248` verified shots, `100.0%` coarse & fine region coverage) validated every Phase 3 prediction:
- **Compact Real-ISA Depth:** Mean transpiled ISA 2Q depth `12.1–16.2` (`41.0–57.6` CZ gates) as converged regions drop zero-coupling ZZ terms in Fine Round 2.
- **High Hardware Fidelity:** Mean sampled QPU energy stayed within **`+0.067` to `+0.092`** energy units of the exact noiseless analytical $p=1$ expectation, achieving **`< 0.4%` final MRF energy gap** vs. Classical SA and Ideal Aer across all 4 scenes.
- **Multi-Scene Real-QPU Accuracy:** `Motorcycle` **`1.892 px`** (beats v1 `3.076 px` by −38.5% and CPU `1.939 px`), `Piano` **`1.561 px`** (beats CPU `1.906 px` and edges out CUDA SGM on depth MAE `0.0647 m` vs `0.0654 m`), `Adirondack` **`1.615 px`** (beats CPU `2.643 px` by −38.9%), and `Playtable` `2.620 px` (beats v2 SA `2.641 px`). Full hardware logs and job IDs appear in [`docs/hardware_execution_report.md`](hardware_execution_report.md).
