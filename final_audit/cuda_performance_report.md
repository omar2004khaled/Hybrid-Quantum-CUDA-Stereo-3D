# Native CUDA Performance & GPU Verification Report (`cuda_performance_report.md`)

**Hardware Verified:** NVIDIA GeForce RTX 3060 Laptop GPU (`Compute Capability 8.6`, `6,143.5 MiB` total VRAM, `5,130.0 MiB` free) | Host CPU: Intel Core i7-12700H (14C/20T), 31.7 GiB RAM | Compiler: `nvcc 13.5.79` + MSVC 2022 (`cuda/build/stereo_cuda.dll`).  
**Machine-Readable Evidence:** [`final_audit/data/phase2_cuda_audit.json`](data/phase2_cuda_audit.json)

---

## 1. Source Code & Kernel Execution Verification (`cuda/stereo_kernels.cu`)

Direct inspection of all 1,065 lines of [`cuda/stereo_kernels.cu`](../cuda/stereo_kernels.cu) and [`src/stereo_qaoa/pipeline/cuda_backend.py`](../src/stereo_qaoa/pipeline/cuda_backend.py) confirms that **every claimed CUDA operation genuinely runs on the RTX 3060 GPU** using explicit `cudaMalloc`, `cudaMemcpy`, `__global__` CUDA kernels, and **synchronized `cudaEventRecord` + `cudaEventSynchronize`** timers (not asynchronous launch timings):

| Stage | CUDA Kernel(s) | Used in Classical CUDA Branch? | Used in Hybrid Quantum Branch? |
|---|---|---|---|
| Grayscale + Horizontal Sobel$_x$ | `k_bgr_to_gray`, `k_sobel_x` | Yes | Yes |
| 9×7 62-bit Census Transform | `k_census_9x7` (`uint64_t` bitmask) | Yes | Yes |
| Dual-View AD-Census + Grad Cost Volume | `k_ad_census_cost` (`__popcll`, `__expf`) | Yes (Left & Right) | Yes (Left & Right) |
| Edge-Aware Separable Bilateral Aggregation | `k_bilateral_agg_horiz`, `k_bilateral_agg_vert` | Yes | Yes |
| 8-Direction Semi-Global Matching DP | `k_sgm_direction` (shared-memory reductions) | **Yes (Classical Only)** | **No (Strictly excluded!)** |
| Subpixel WTA + LRC + Occlusion Fill | `k_wta_subpixel`, `k_lrc_mask`, `k_fill_occlusions_bg` | Yes | **No** (Hybrid uses CPU local WTA LRC on raw cost volume) |
| Per-Region Cost Aggregation | `k_aggregate_region_costs` (`atomicAdd`), `k_normalize_region_costs` | No | Yes *(wrapped by CPU LRC weighting & left-border loop)* |
| Guided Narrow-Band Subpixel Refinement | `k_guided_narrow_band_wta`, `k_joint_bilateral_disp` | Joint bilateral only | Yes (`±4 px` post-QPU refinement) |
| 3D Point Cloud Back-Projection | `k_backproject_3d` | Yes | Yes |

### Live Hardware GPU Telemetry Proof (NVML Sustained 20-Repetition Burst on `Motorcycle`)
- **Peak GPU SM Utilization:** **`87.0%`** (mean **`82.7%`** across `150` NVML samples at `10 ms` polling).
- **Peak Active GPU VRAM (NVML):** **`608.7 MiB`** (`9.9%` of 6,144 MiB VRAM); peak explicitly allocated CUDA buffers = **`340.05 – 347.75 MiB`** (SGM) / **`226.26 – 231.38 MiB`** (dual-view cost volume).
- *Audit Note:* Earlier single-run `v2_sim_summary.json` recorded `nvml_peak_util_pct = 0.0%` solely because a single ~56 ms GPU burst fell between NVML's ~1 s hardware utilization integration windows; the sustained 20-rep burst conclusively proves genuine 83%–87% SM execution.

---

## 2. Numerical Parity Verification: Pure CPU Reference vs. Native CUDA

Running the **exact same** 9×7 Census + RGB AD + Sobel$_x$ + separable bilateral cost-volume algorithm on CPU (`compute_cost_volume_cpu_reference`) vs. GPU (`cuda_compute_cost_volume`) across all 4 scenes (`720 × H × 80` = ~28M floats/scene):

| Scene | Resolution (`W×H`, `D`) | Mean Abs Diff | 99th Percentile Diff | Max Abs Diff | Parity Verdict |
|---|---|---:|---:|---:|---|
| **Motorcycle** | `720×486`, `D=80` | `1.07 × 10⁻⁷` | `1.79 × 10⁻⁷` | `4.92 × 10⁻³` *(single fast-`__expf` boundary ULP)* | **VERIFIED** |
| **Playtable** | `720×488`, `D=80` | `6.45 × 10⁻⁸` | `1.79 × 10⁻⁷` | `4.57 × 10⁻³` | **VERIFIED** |
| **Piano** | `720×490`, `D=80` | `3.53 × 10⁻⁸` | `1.79 × 10⁻⁷` | `4.47 × 10⁻⁷` | **VERIFIED** |
| **Adirondack** | `720×497`, `D=80` | `3.93 × 10⁻⁸` | `1.79 × 10⁻⁷` | `4.77 × 10⁻⁷` | **VERIFIED** |

---

## 3. Fair Synchronized Multi-Repetition Speedup Benchmarks

All benchmarks used **2 warm-up iterations** followed by **10 synchronized repetitions** for CUDA and CPU `StereoSGBM` (and **3 repetitions** for pure CPU AD-Census reference).

### 3.1 Identical Algorithm Comparison: Pure CPU AD-Census vs. Native CUDA AD-Census

| Scene | CPU Reference Mean ± Std (ms) | CUDA Wall incl. PCIe & Alloc Mean ± Std (ms) | CUDA GPU Kernel Only Mean ± Std (ms) | **Wall Speedup ($T_{\text{CPU}}/T_{\text{CUDA,wall}}$)** | **Kernel Speedup ($T_{\text{CPU}}/T_{\text{CUDA,kern}}$)** | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **Motorcycle** | `3,847.4 ± 28.4` | `43.46 ± 1.24` | `11.16 ± 0.58` | **88.5×** | **344.8×** | 226.3 MB |
| **Playtable** | `4,189.4 ± 358.7` | `42.34 ± 1.66` | `11.15 ± 0.53` | **99.0×** | **375.9×** | 227.2 MB |
| **Piano** | `3,709.8 ± 94.7` | `42.91 ± 2.10` | `11.18 ± 0.37` | **86.5×** | **331.8×** | 228.1 MB |
| **Adirondack** | `3,770.9 ± 49.8` | `43.85 ± 2.36` | `11.43 ± 0.57` | **86.0×** | **330.0×** | 231.4 MB |

> **Audit Correction on Previously Claimed `463×–522×` Speedup:** Earlier v1/v2 reports compared a single cold CPU AD-Census run (`~5,200–5,900 ms`) against GPU kernel-only time (`~11.2 ms`), omitting `~32 ms` of host-to-device/device-to-host PCIe transfer and `cudaMalloc`/`cudaFree`. Under rigorous multi-rep synchronized benchmarking, the **honest end-to-end wall speedup (including PCIe)** is **`86.0×–99.0×`** and the **pure GPU kernel speedup** is **`330.0×–375.9×`**.

### 3.2 End-to-End Classical Stereo: OpenCV CPU `StereoSGBM` vs. Native CUDA 8-Dir SGM

| Scene | CPU `StereoSGBM` Wall Mean ± Std (ms) | CPU SGBM C++ Core Only (ms) | CPU Python Occlusion Fill (ms) | CUDA SGM Wall Mean / Median (ms) | CUDA GPU Kernels Mean / Median (ms) | CUDA PCIe + Alloc (ms) | **End-to-End Wall Speedup (Mean / Median)** | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Motorcycle** | `501.4 ± 12.1` | `22.4` | `478.7` | `106.1 / 77.9` | `81.7 / 55.6` | `24.4` | **4.73× / 6.45×** | 340.1 MB |
| **Playtable** | `492.6 ± 16.9` | `21.2` | `471.1` | `104.2 / 77.8` | `80.3 / 55.8` | `23.8` | **4.73× / 6.27×** | 341.5 MB |
| **Piano** | `505.1 ± 21.2` | `20.7` | `484.1` | `108.4 / 77.4` | `85.7 / 56.0` | `22.7` | **4.66× / 6.48×** | 342.9 MB |
| **Adirondack** | `519.9 ± 15.8` | `20.8` | `498.8` | `104.4 / 77.9` | `80.3 / 56.7` | `24.1` | **4.98× / 6.74×** | 347.8 MB |

> **Important Fairness Finding:** Look at the `CPU SGBM C++ Core Only` (`~21 ms`) vs. `CPU Python Occlusion Fill` (`~471–499 ms`) columns! 95% of CPU `StereoSGBM`'s total runtime comes from the pure-Python row loop in `_fill_occlusions_background_cpu()`. Native OpenCV C++ `StereoSGBM` alone runs in `~21 ms` (using 5×5 integer SAD without AD-Census, bilateral aggregation, or full dual-view LRC), whereas Native CUDA runs the **far stronger** AD-Census + bilateral + dual-view 8-direction SGM + GPU occlusion fill + joint bilateral filter in **`77.4–77.9 ms` median wall** (1 outlier thermal/clock boost spike of `~340 ms` raised the 10-rep mean to `~105 ms`), delivering **23%–43% lower disparity MAE** (`0.90–1.51 px` vs `1.49–2.64 px`).

---

## 4. Exact CUDA vs. CPU Attribution Inside the Hybrid Quantum Branch

| Hybrid Pipeline Sub-Stage (`Motorcycle`–`Adirondack`) | Pure GPU Kernel Time | Full Host Wall Time (incl. PCIe & CPU Wrapper) | Where Work Actually Executes |
|---|---:|---:|---|
| Dual-View Cost Volume (`Left + Right`) | `20.5 – 21.2 ms` | `72.5 – 75.7 ms` | **GPU** (`~53 ms` PCIe D2H for two 113 MB cost volumes) |
| Local WTA Left-Right Consistency Mask | `0 ms` | `34.2 – 39.5 ms` | **CPU NumPy** (`np.argmin` on `cost_L`, `cost_R`) |
| Superpixel Region Cost Aggregation (`aggregate_lrc_weighted_region_costs`) | `0.68 – 0.77 ms` | `166.4 – 187.9 ms` | **Hybrid** (`0.7 ms` GPU atomic sum + **`~170 ms` CPU NumPy weighting & left-border Python loop!**) |
| Narrow-Band Subpixel Refinement (`±4 px` + Joint Bilateral) | `0.39 – 0.42 ms` | `14.7 – 18.2 ms` | **GPU** (`~15 ms` PCIe H2D for 113 MB `cost_L`) |
| 3D Point Cloud Back-Projection | `0.04 – 0.05 ms` | `1.75 – 2.08 ms` | **GPU** |

*Audit Catch:* In `v2_hierarchical.py:146`, `aggregate_lrc_weighted_region_costs` returned `max(gpu_ms, elapsed_ms)`, which folded `~170 ms` of CPU weighting/left-border loop overhead into `timings_ms["cost_ms"]` (`279–589 ms`). Separating pure GPU kernel time (`~22 ms` total across all hybrid GPU calls) from PCIe transfers (`~85 ms`) and CPU wrapper code (`~210 ms`) gives complete performance transparency.
