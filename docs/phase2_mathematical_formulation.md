# Phase 2 — Mathematical Formulation & Hybrid Quantum–CUDA Architecture

## 1. Common Stereo Optimization Problem

Given a rectified stereo image pair $(I_L, I_R)$ of dimensions $H \times W$ with discrete disparity space $\mathcal{D} = \{0, 1, \dots, D_{\max}-1\}$, stereo matching seeks a disparity field $D: \Omega \to \mathcal{D}$ minimizing the Markov Random Field (MRF) energy functional:

$$
E(D) = \sum_{p \in \Omega} C(p, D_p) \;+\; \lambda \sum_{(p, q) \in \mathcal{N}_4} w_{pq}\, V(D_p, D_q)
$$

### 1.1 Data Term: Edge-Aggregated AD-Census + Horizontal Gradient Cost $C(p, d)$

Following Mei et al. (CVPR 2011), we combine three complementary matching cues computed identically on GPU (`cuda/stereo_kernels.cu`) and verified on CPU:

1. **Absolute RGB Difference (AD):**
   $$\text{AD}(p, d) = \frac{1}{3}\sum_{c \in \{R, G, B\}} \left| I_L^c(p) - I_R^c(p - (d, 0)) \right|$$
2. **$9 \times 7$ 62-bit Census Transform Hamming Distance (HD):**
   Each pixel's local rank structure is packed into a 62-bit `uint64_t` bitstring comparing all 62 neighbors in a $9 \times 7$ window against the center grayscale intensity. The matching dissimilarity is $\text{HD}(p, d) = \text{popcount}(\text{Census}_L(p) \oplus \text{Census}_R(p - (d, 0)))$, providing strong invariance to radiometric gain/bias differences.
3. **Horizontal Sobel Gradient Difference ($\nabla_x$):**
   $$G(p, d) = \left|\nabla_x I_L(p) - \nabla_x I_R(p - (d, 0))\right|$$

These cues are robustly bounded via $\rho(x, \tau) = 1 - \exp(-x/\tau)$ and combined:
$$
C_{\text{raw}}(p, d) = \frac{1}{2.5}\Big[\rho(\text{AD}(p, d), \lambda_{\text{AD}}) + \rho(\text{HD}(p, d), \lambda_{\text{Census}}) + 0.5\,\rho(G(p, d), \lambda_{\nabla})\Big] \in [0, 1]
$$
followed by separable edge-aware bilateral aggregation (spatial $\sigma_s = 3.5$, color $\sigma_c = 18.0$) to produce the unified cost volume $C(p, d)$.

### 1.2 Smoothness Term: Discontinuity-Preserving Edge-Aware Potential $V(D_p, D_q)$

$$
w_{pq} = \exp\!\left(-\frac{\|I_L(p) - I_L(q)\|_2}{\sigma_c}\right), \qquad
V(d_p, d_q) = \min\!\left(|d_p - d_q|,\; \tau_s\right)
$$

The color-adaptive edge weight $w_{pq}$ reduces smoothness penalties across object silhouettes (preserving sharp foreground/background transitions), while the truncated linear potential $\min(|d_p - d_q|, \tau_s)$ penalizes gradual surface noise without over-smoothing genuine depth discontinuities.

---

## 2. Region-Level MRF & QUBO Conversion for QAOA

### 2.1 Why Direct Pixel-Level QUBO Is Infeasible on Near-Term QPUs

At working resolution $720 \times 486$ ($349{,}920$ pixels) with $D = 80$ disparities:
- Direct one-hot encoding requires $349{,}920 \times 80 \approx 2.80 \times 10^7$ qubits.
- Direct 7-bit binary encoding requires $349{,}920 \times 7 \approx 2.45 \times 10^6$ qubits.
- Even decomposing into $4 \times 4$ pixel patches (16 pixels) requires $\sim 21{,}870$ separate QPU tiles, exceeding IBM Open Plan's 10-minute monthly budget by orders of magnitude.

### 2.2 Edge-Aligned Superpixel Lattice Partition (100% Full-Image Coverage)

To ensure **every valid pixel in the entire image participates in real-QPU optimization** while preserving crisp object boundaries:

1. **CUDA** computes the full-resolution cost volume $C(p, d) \in \mathbb{R}^{H \times W \times D}$.
2. We partition the image into a regular topological lattice of $R \times C = 13 \times 17 = 221$ **edge-aligned SLIC superpixels** (initialized on a $13 \times 17$ grid, refined in 5D Lab+XY space so boundaries conform tightly to true object contours while preserving each region's $(r, c)$ 4-neighbor planar lattice adjacency).
3. **CUDA** aggregates per-region matching cost profiles on GPU (`cuda_aggregate_region_costs`):
   $$\bar{C}_r(d) = \frac{1}{|r|} \sum_{p \in r} C(p, d)$$
4. The region-level MRF optimizes the **exact same energy structure**:
   $$E_{\text{reg}}(D_R) = \sum_{r=0}^{220} \bar{C}_r(D_r) + \lambda_{\text{reg}} \sum_{(r, s) \in \mathcal{E}_4} w_{rs}\, \min\!\left(|D_r - D_s|,\; \tau_s\right)$$
   where $w_{rs} = \exp(-\|\bar{I}_r - \bar{I}_s\|_2 / \sigma_{c,\text{reg}})$ measures mean-color similarity between adjacent superpixels.

### 2.3 Binary Encoding Trade-Off Analysis (One-Hot vs. Binary vs. Multi-Round Fusion-Move)

For $N_{\text{tile}}$ regions in a tile choosing among $K$ candidate disparities extracted from $\bar{C}_r(d)$:

| Encoding Scheme | Qubits / Region | Penalty Constraints | Feasible Bitstring Fraction | Max 2-Qubit Couplings per Edge | Exactness for Truncated $V(d_p, d_q)$ |
|---|---:|---|---:|---:|---|
| **One-Hot ($K=4$)** | $K = 4$ | $P(\sum_k x_{r,k} - 1)^2$ | $(4/16)^{N} = 4^{-N}$ | $K^2 = 16$ (+ 6 intra-region) | Exact |
| **Compact Binary ($K=4$)** | $\log_2 K = 2$ | None | $100\%$ | $4$ (only if $V$ is quadratic!) | Approximate (requires quadratic $V$ or ancillas for truncated $V$) |
| **Multi-Round Binary Fusion-Move ($T$ rounds)** | **$1$ per round** | **None** | **$100\%$** | **$1$ (pure planar 2D lattice!)** | **100% Exact for ANY $V(d_p, d_q)$** |

#### Mathematical Derivation of Exact Binary Fusion-Move QUBO

In each fusion round $t \in \{1, \dots, T\}$, every region $r$ holds two candidate disparities $(d_r^{(0)}, d_r^{(1)})$:
- **Round 1 (Multi-Modal Ambiguity Resolution):** $d_r^{(0)} = \arg\min_d \bar{C}_r(d)$ (CUDA primary mode) and $d_r^{(1)}$ = strongest distinct secondary local minimum separated by $\ge 4$ px (or neighbor median proposal if unimodal).
- **Round 2 (Global Smoothness & Occlusion Propagation):** $d_r^{(0)} = D_r^{(1)}$ (Round-1 QAOA assignment) and $d_r^{(1)}$ = color-weighted consensus disparity of adjacent superpixels (resolving textureless surfaces and occluded boundaries).

Introducing one binary variable $x_r \in \{0, 1\}$ per region ($d_r(x_r) = d_r^{(0)}$ if $x_r=0$, $d_r^{(1)}$ if $x_r=1$):

- **Unary term:**
  $$C_r(x_r) = \bar{C}_r(d_r^{(0)}) + \underbrace{\left(\bar{C}_r(d_r^{(1)}) - \bar{C}_r(d_r^{(0)})\right)}_{q_r} x_r$$
- **Pairwise term (exact bilinear expansion for ANY $V$):**
  Let $E_{ab}^{(rs)} = \lambda_{\text{reg}} w_{rs} V\!\left(d_r^{(a)}, d_s^{(b)}\right)$ for $a, b \in \{0, 1\}$. Then:
  $$E_{rs}(x_r, x_s) = E_{00}^{(rs)} + (E_{10}^{(rs)} - E_{00}^{(rs)}) x_r + (E_{01}^{(rs)} - E_{00}^{(rs)}) x_s + \underbrace{(E_{11}^{(rs)} - E_{10}^{(rs)} - E_{01}^{(rs)} + E_{00}^{(rs)})}_{Q_{rs}} x_r x_s$$

Notice that when $Q_{rs} < 0$ (which occurs frequently with truncated potentials and crossing depth proposals), the resulting pairwise interaction is **non-submodular**, making exact classical graph-cut (s-t min-cut) inapplicable — yielding a genuine NP-hard 2D Ising spin glass!

### 2.4 Conversion to Ising Hamiltonian & QAOA Circuit

Substituting $x_r = \frac{1 - Z_r}{2}$ ($Z_r \in \{+1, -1\}$) maps $E_{\text{QUBO}}(x) = c_0 + \sum_i Q_{ii} x_i + \sum_{i < j} Q_{ij} x_i x_j$ exactly to the diagonal Ising cost Hamiltonian:

$$
H_C = E_0 I + \sum_{i=0}^{n-1} h_i Z_i + \sum_{(i, j) \in \mathcal{E}} J_{ij} Z_i Z_j
$$
with:
$$
h_i = -\frac{Q_{ii}}{2} - \frac{1}{4}\sum_{j \neq i} Q_{ij}, \qquad
J_{ij} = \frac{Q_{ij}}{4}, \qquad
E_0 = c_0 + \frac{1}{2}\sum_i Q_{ii} + \frac{1}{4}\sum_{i < j} Q_{ij}
$$

The depth-$p$ QAOA ansatz prepares:
$$
|\psi(\boldsymbol{\gamma}, \boldsymbol{\beta})\rangle = \prod_{\ell=1}^{p} \left[ \exp\!\left(-i \beta_\ell \sum_{j=0}^{n-1} X_j\right) \exp\!\left(-i \gamma_\ell H_C\right) \right] |+\rangle^{\otimes n}
$$

- **Exact Analytical $p=1$ Parameter Optimization:** Following Ozaeta, van Dam & McMahon (*Quantum Sci. Technol.* 2022), for any Ising Hamiltonian $H_C = \sum_i h_i Z_i + \sum_{ij} J_{ij} Z_i Z_j$ on an arbitrary graph, the exact noiseless expectation value $\langle \gamma, \beta | H_C | \gamma, \beta \rangle$ has a closed-form $O(|\mathcal{E}|)$ expression! We evaluate this exact analytical formula to find optimal $(\gamma^*, \beta^*)$ classically in milliseconds (avoiding wasteful variational loops on QPU), then execute the transpiled QAOA circuit at $(\gamma^*, \beta^*)$ on the simulator or real IBM Heron QPU to sample candidate bitstrings!
- **Circuit Depth & Heavy-Hex Connectivity:** A $5 \times 5 = 25$-qubit planar grid has only 40 edges (edge-chromatic number 4 -> 4 parallel ZZ layers before routing). On IBM Heron (156 qubits, heavy-hex topology, native `cz` + `rz` + `sx`), `generate_preset_pass_manager(optimization_level=3)` maps 25 qubits onto a high-fidelity contiguous subgraph with shallow 2-qubit depth ($\sim 25$–$55$ CZ layers).

### 2.5 Overlapping Tile Decomposition & Boundary Coordination

- The $13 \times 17 = 221$ superpixel lattice is covered by **$3 \times 4 = 12$ overlapping $5 \times 5$ tiles** (stride 4 in both dimensions -> **exact 1-region overlap border** on every horizontal and vertical seam).
- **4-Color Parallel Batching:** Tiles are partitioned into 4 non-overlapping color classes by `(tile_row % 2, tile_col % 2)`:
  - Color 0 (4 tiles), Color 1 (4 tiles), Color 2 (2 tiles), Color 3 (2 tiles).
  - Within each color class, tiles are disjoint and submitted together in a **single batched `SamplerV2` job**.
- **Boundary Message Passing:** Before solving tile $T$ in Color $c$, every exterior neighbor $v \notin T$ adjacent to a boundary superpixel $u \in T$ injects its exact boundary coupling energy $\Delta q_u = \lambda_{\text{reg}} \sum_{v \notin T} w_{uv}\,[V(d_u^{(1)}, D_v^{\text{curr}}) - V(d_u^{(0)}, D_v^{\text{curr}})]$ into the QUBO linear term $Q_{uu}$. Overlap seams solved in earlier batches thus directly steer adjacent tiles, and shared overlap pixels retain the lower global-energy assignment.

### 2.6 Decoding, Validation & QAOA-Guided Full-Resolution Refinement

1. From the $S$ measured bitstrings $\{x^{(1)}, \dots, x^{(S)}\}$ returned by `SamplerV2`, every bitstring is 100% feasible (no penalty violation filtering needed for Fusion-Move; for One-Hot benchmark comparisons, we explicitly track feasible-shot fraction and project/discard invalid shots).
2. We evaluate exact tile QUBO energy $E(x^{(s)})$ for every measured bitstring and select the lowest-energy measured sample $x^*$ (also logging mean energy, approximation ratio, and top-shot margin).
3. Assembling all 12 tiles yields the **raw QAOA region disparity map** $D_R^{\text{QAOA}}$ (evaluated directly against Exact, Classical SA/ICM, Ideal QAOA, and Noisy QAOA on $E_{\text{reg}}$).
4. Finally, **CUDA** (`cuda_guided_refine_disparity`) performs **narrow-band subpixel surface refinement** restricted strictly to $[D_R^{\text{QAOA}}(p) - 3,\; D_R^{\text{QAOA}}(p) + 3]$ px with quadratic parabola interpolation and edge-preserving joint bilateral filtering. Because the band is tightly bounded ($\pm 3$ px), CUDA cannot undo a wrong quantum mode decision—it only resolves smooth slanted surfaces and crisp subpixel boundaries for high-fidelity 3D reconstruction.

---

## 3. System Architecture Diagram

```mermaid
flowchart TD
    IN["Calibrated Stereo Pair (im0.png, im1.png, calib.txt)"] --> PREP["Common Preprocessing (CPU)<br/>Load, Scale, Rectify, Validate Epipolar |dy|"]
    PREP --> CPU_BASE["Approach A: Classical CPU<br/>OpenCV StereoSGBM + LRC + Median Filter"]
    PREP --> CUDA_CV["CUDA Native Kernels (RTX 3060 sm_86)<br/>9x7 Census + AD + Sobel_x + Bilateral Cost Volume C(p,d)"]
    CUDA_CV --> CUDA_OPT["Approach B: CUDA Classical<br/>8-Dir GPU SGM DP + Subpixel WTA + LRC + Joint Bilateral"]
    CUDA_CV --> REG["Hybrid Prep (CPU + CUDA)<br/>13x17 Edge-Aligned SLIC Superpixels (221 regions)<br/>GPU Region Cost Aggregation + Multi-Mode Candidates"]
    REG --> DECOMP["Overlapping 5x5 Tile Decomposition (12 tiles, 4 color batches)<br/>Exact Fusion-Move QUBO -> Ising H_C + Boundary Fields"]
    DECOMP --> CLASS_QUBO["Fair QUBO Baselines<br/>Exact (small) & Simulated Annealing / ICM"]
    DECOMP --> QAOA_SIM["QAOA Validation<br/>Ideal Aer & Noisy Aer Simulators"]
    DECOMP --> QPU["Approach C: Real IBM Quantum QPU<br/>Transpiled ISA QAOA -> Batched SamplerV2 (100% Full Image)"]
    QPU --> DECODE["Bitstring Energy Decoding & Overlap Coordination<br/>Full-Image Region Disparity Map D_R"]
    DECODE --> REFINE["CUDA Narrow-Band Subpixel Refinement (+-3 px)<br/>& GPU 3D Back-Projection"]
    CPU_BASE --> EVAL["Unified Evaluation & 3D Reconstruction<br/>MAE, Bad-px %, Unified E(D), Depth Error, Runtime, Open3D Point Clouds & Meshes"]
    CUDA_OPT --> EVAL
    REFINE --> EVAL
```
