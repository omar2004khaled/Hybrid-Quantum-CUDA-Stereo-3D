# Independent Accuracy & Statistical Benchmark Report (`statistical_benchmark_report.md`)

**Audit Scope:** Complete independent recalculation of all 24 reported benchmarks (4 scenes × 6 methods) directly from raw Middlebury `.pfm` ground truth, `calib.txt`, and saved `.npy` prediction maps; followed by multi-seed stochastic validation (`N = 10` Classical SA, `N = 10` Ideal QAOA `512` shots, `N = 5` Ideal QAOA `1,024` shots, `N = 3` Noisy QAOA `256` shots, `N = 1` equal-shot Noisy QAOA `1,024` shots) and paired spatial-block hypothesis tests (`1,335–1,395` independent `16×16` blocks per scene).  
**Machine-Readable Evidence:** [`final_audit/data/phase3_accuracy_and_stats.json`](data/phase3_accuracy_and_stats.json), [`final_audit/final_benchmark_results.csv`](final_benchmark_results.csv)  
**Visual Summary:** [`final_audit/final_visual_results/summary_ablation_and_stats.png`](final_visual_results/summary_ablation_and_stats.png)

---

## 1. Independent Recalculation & Ground-Truth Mask Verification

Every prediction `.npy` file and raw Middlebury `disp0.pfm` was reloaded and evaluated from scratch without reading any prior summary JSON:

| Audit Check | Result Across All 4 Scenes (`24` Scene × Method Pairs) | Status |
|---|---|---|
| Raw `disp0.pfm` downsampling & scale factor parity | `100%` exact match (`gt_independent_reload_exact_match = True`) | **VERIFIED** |
| Identical image shapes, finite pixels & GT mask across all 6 methods | `Motorcycle: 340,043 px` (`97.2%`), `Piano: 332,283 px` (`94.2%`), `Adirondack: 355,721 px` (`99.4%`), `Playtable: 340,457 px` (`96.9%`) | **VERIFIED** |
| Max `|recomputed - reported|` Disparity MAE | **`0.000000 px`** | **EXACT MATCH** |
| Max `|recomputed - reported|` Bad-2px % | **`0.000000 %`** | **EXACT MATCH** |
| Max `|recomputed - reported|` Metric Depth MAE | **`0.000000 m`** | **EXACT MATCH** |
| Evaluation leakage check | `None detected` (GT never enters cost volumes, LRC, superpixels, QUBOs, or refinement) | **VERIFIED** |

---

## 2. Multi-Seed Stochastic Distributions & 95% Confidence Intervals

> **Shot-Budget Asymmetry Discovered in Phase 0–1:** Original v2 defaults (`configs/experiments_v2.yaml`) used `1,024` shots for Real IBM QPU, `512` shots for Ideal QAOA Sim, and `256` shots for Noisy QAOA Sim. Below we evaluate **both** the v2 defaults AND **equal-shot `1,024`-shot** Ideal and Noisy simulations to remove shot-count bias cleanly.

### 2.1 Refined Disparity MAE (px) Across Multiple Random Seeds

| Scene | Real IBM QPU (`1,024` sh, single live run) | Classical SA (`10` seeds) Mean ± Std `[min..max]` | Ideal QAOA `512` sh (`10` seeds) Mean ± Std `[95% CI]` | Ideal QAOA `1,024` sh (`5` seeds) Mean ± Std `[95% CI]` | Noisy QAOA `256` sh (`3` seeds) Mean ± Std `[95% CI]` | Noisy QAOA `1,024` sh (`1` seed) |
|---|---:|---|---|---|---|---:|
| **Motorcycle** | `1.8919` | `1.9012 ± 0.0000` `[1.9012..1.9012]` | `1.8803 ± 0.0203` `[1.8658, 1.8948]` | `1.8744 ± 0.0235` `[1.8453, 1.9036]` | `1.8881 ± 0.0077` `[1.8689, 1.9073]` | `1.8416` |
| **Piano** | `1.5612` | `1.5685 ± 0.0000` `[1.5685..1.5685]` | `1.5813 ± 0.0298` `[1.5600, 1.6026]` | `1.5753 ± 0.0247` `[1.5447, 1.6059]` | `1.5780 ± 0.0541` `[1.4437, 1.7123]` | `1.6283` |
| **Adirondack** | `1.6148` | `1.6371 ± 0.0000` `[1.6371..1.6371]` | `1.6660 ± 0.0234` `[1.6493, 1.6827]` | `1.6252 ± 0.0452` `[1.5691, 1.6813]` | `1.6434 ± 0.0320` `[1.5638, 1.7230]` | `1.6315` |
| **Playtable** | `2.6201` | `2.6405 ± 0.0000` `[2.6405..2.6405]` | `2.3808 ± 0.4251` `[2.0767, 2.6849]` | `2.6030 ± 0.0367` `[2.5575, 2.6486]` | `2.5569 ± 0.0133` `[2.5239, 2.5899]` | `1.5427` |

### 2.2 Three Critical Statistical Insights
1. **Classical SA Is Deterministic on 25-Variable Planar Stereo Tiles (`std = 0.0000` across all 40 runs!):** With `20 reads × 180 sweeps`, Classical SA reliably locates the exact same global minimum on every 25-variable tile across all 10 seeds (`42..51`), yielding the lowest fine MRF energy (`332.04`, `299.42`, `324.63`, `343.62`).
2. **Real IBM QPU Falls Squarely Inside Equal-Shot QAOA's 95% Confidence Interval on ALL 4 Scenes:**
   - `Motorcycle`: QPU `1.8919` ∈ Ideal-1024 95% CI `[1.8453, 1.9036]`
   - `Piano`: QPU `1.5612` ∈ Ideal-1024 95% CI `[1.5447, 1.6059]`
   - `Adirondack`: QPU `1.6148` ∈ Ideal-1024 95% CI `[1.5691, 1.6813]`
   - `Playtable`: QPU `2.6201` ∈ Ideal-1024 95% CI `[2.5575, 2.6486]`
   This proves live `ibm_kingston` hardware fidelity tracks ideal 1,024-shot QAOA within normal sampling variance!
3. **Bimodal Left-Border Switching Explains `Playtable`'s `±0.425 px` Variance:** On `Playtable`, 2 of 10 Ideal-512 seeds (min `1.5138 px`) and the single Noisy-1024 seed (`1.5427 px`) stochastically escaped the misspecified left-border local minimum while the majority of seeds (`median = 2.5805 px`, Ideal-1024 `2.6030 px`, QPU `2.6201 px`, SA `2.6405 px`) converged to the lower-MRF-energy left-border trap.

---

## 3. Paired Spatial-Block Statistical Comparisons (`1,335–1,395` Independent `16×16` Blocks/Scene)

To avoid inflated p-values from adjacent pixel autocorrelation, we aggregated pixel absolute errors into non-overlapping `16×16` spatial blocks (`≥ 32` valid GT pixels per block) and ran both **paired t-tests** and non-parametric **Wilcoxon signed-rank tests** ($\alpha = 0.05$):

| Scene ($N_{\text{blocks}}$) | **Real QPU vs. Classical SA** (Mean / Median $\Delta$, Wilcoxon $p$) | **Real QPU vs. CPU SGBM** (Mean / Median $\Delta$, Wilcoxon $p$) | **CUDA SGM vs. Real QPU** (Mean / Median $\Delta$, Wilcoxon $p$) | **CUDA SGM vs. CPU SGBM** (Mean / Median $\Delta$, Wilcoxon $p$) |
|---|---|---|---|---|
| **Motorcycle** (`1,350`) | `−0.012 / 0.000 px`, **$p = 0.979$ (NS)** | `−0.065 / +0.006 px`, $p = 3.6\times 10^{-4}$ *(mixed: QPU lower mean, CPU lower median)* | `−0.768 / −0.024 px`, **$p = 4.4\times 10^{-49}$ (CUDA wins)** | `−0.833 / −0.025 px`, **$p = 1.8\times 10^{-31}$ (CUDA wins)** |
| **Piano** (`1,335`) | `−0.011 / 0.000 px`, **$p = 0.215$ (NS)** | `−0.374 / −0.045 px`, **$p = 1.0\times 10^{-16}$ (QPU wins)** | `−0.082 / −0.009 px`, **$p = 2.1\times 10^{-11}$ (CUDA wins)** | `−0.456 / −0.058 px`, **$p = 2.7\times 10^{-45}$ (CUDA wins)** |
| **Adirondack** (`1,395`) | `−0.023 / 0.000 px`, **$p = 0.304$ (NS)** | `−1.025 / −0.056 px`, **$p = 3.5\times 10^{-32}$ (QPU wins)** | `−0.111 / −0.001 px`, **$p = 2.2\times 10^{-4}$ (CUDA wins)** | `−1.136 / −0.061 px`, **$p = 2.1\times 10^{-53}$ (CUDA wins)** |
| **Playtable** (`1,346`) | `−0.021 / 0.000 px`, **$p = 0.169$ (NS)** | `+0.991 / −0.047 px`, $p = 1.2\times 10^{-3}$ *(CPU wins mean; QPU better interior median)* | `−1.601 / −0.030 px`, **$p = 1.4\times 10^{-55}$ (CUDA wins)** | `−0.611 / −0.083 px`, **$p = 1.1\times 10^{-96}$ (CUDA wins)** |

### Statistical Verdict
- **Is the reported Real IBM QPU improvement over Classical SA (`−0.007` to `−0.022 px`) statistically significant?** **NO.** Across **4 out of 4 scenes**, the median block difference is exactly **`0.000 px`** and paired Wilcoxon tests are completely non-significant (**$p = 0.169 \text{ to } 0.979$**). Furthermore, across 10 seeds, Ideal QAOA `512` shots actually has slightly *higher* mean MAE than SA on `Piano` (`1.581 vs 1.569`) and `Adirondack` (`1.666 vs 1.637`). The small single-run QPU edge over SA is **statistically indistinguishable from random finite-shot variance** and must **never** be framed as quantum superiority over SA.
- **Which methods DO demonstrate statistically significant advantages?**
  1. **Native CUDA AD-Census SGM** significantly outperforms BOTH CPU `StereoSGBM` ($p < 10^{-30}$) and Real IBM QPU ($p \le 2.2\times 10^{-4}$) across **all 4 scenes**.
  2. **Real IBM `ibm_kingston` QPU** significantly outperforms OpenCV CPU `StereoSGBM` on **`Piano` ($p = 1.0\times 10^{-16}$)** and **`Adirondack` ($p = 3.5\times 10^{-32}$)**, achieves lower mean/depth MAE on `Motorcycle` (mixed block median), and loses on `Playtable` mean MAE due to the left-occlusion strip.
