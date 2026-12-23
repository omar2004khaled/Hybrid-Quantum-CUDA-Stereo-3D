# Phase 1 Forensic Audit Report — Verification of Existing v1 Baseline

**Audit Timestamp:** `2026-12-23T00:11:21Z`  
**Audit Script:** `scripts/v2_01_forensic_audit.py`  
**Machine-Readable Evidence:** `outputs/v2_audit/forensic_audit.json`  
**Policy:** Read-only forensic inspection. No v1 baseline outputs, logs, or disparity maps were altered.

---

## 1. Independent Live IBM Quantum Job Verification (9 / 9 Jobs)

Every archived IBM Quantum job ID from v1 (1 preflight 9-qubit probe + 8 full-image `Motorcycle` batches) was independently re-fetched directly from IBM Quantum Platform (`QiskitRuntimeService.job(job_id)`) and compared bit-for-bit against local archives in `outputs/ibm_qpu_logs/`:

| Job ID | Scene / Round / Batch | Live Backend | Live Status | PUBs Bit-Exact Match | Live Shots | Live QPU (s) | Live RU | Archived RU Match |
|---|---|---|---|---|---:|---:|---:|---|
| `dclglh4f4m3s73chm82g` | `Motorcycle_probe9q` r1 b0 | `ibm_kingston` | `DONE` | **1 / 1 (100%)** | 512 | 3.0 | `0.037275` | Exact |
| `dclglqcs3rfc73bdndi0` | `Motorcycle` r1 b0 | `ibm_kingston` | `DONE` | **4 / 4 (100%)** | 4,096 | 4.0 | `0.053153` | Exact |
| `dclglshkg2os73enqmq0` | `Motorcycle` r1 b1 | `ibm_kingston` | `DONE` | **4 / 4 (100%)** | 4,096 | 4.0 | `0.053163` | Exact |
| `dclglupkg2os73enqmt0` | `Motorcycle` r1 b2 | `ibm_kingston` | `DONE` | **2 / 2 (100%)** | 2,048 | 3.0 | `0.044064` | Exact |
| `dclgm0kf4m3s73chm8k0` | `Motorcycle` r1 b3 | `ibm_kingston` | `DONE` | **2 / 2 (100%)** | 2,048 | 3.0 | `0.044076` | Exact |
| `dclgm3cs3rfc73bdndtg` | `Motorcycle` r2 b0 | `ibm_kingston` | `DONE` | **4 / 4 (100%)** | 4,096 | 4.0 | `0.053031` | Exact |
| `dclgm5kf4m3s73chm8pg` | `Motorcycle` r2 b1 | `ibm_kingston` | `DONE` | **4 / 4 (100%)** | 4,096 | 4.0 | `0.053070` | Exact |
| `dclgm7pkg2os73enqn6g` | `Motorcycle` r2 b2 | `ibm_kingston` | `DONE` | **2 / 2 (100%)** | 2,048 | 3.0 | `0.044034` | Exact |
| `dclgm9sf4m3s73chm8ug` | `Motorcycle` r2 b3 | `ibm_kingston` | `DONE` | **2 / 2 (100%)** | 2,048 | 3.0 | `0.044053` | Exact |

- **Live Account Quota Verified (`service.usage()`):** `31 s` / `0.425919 RUs` consumed; **`569 s` / `9.574081 RUs` remaining** (Open Plan limit `600 s` / `10.0 RUs`).
- **Live Heron Backends Verified:** `ibm_kingston` (`156q`, active, `0` pending jobs), `ibm_fez` (`156q`, active, `1` pending job).
- **Verdict:** **PASS (100% authentic, bit-exact match across all 25 PUBs and 25,088 shots).**

---

## 2. Independent 221-Region & Two-Round Coverage Audit

Reconstructing the overlapping tile map directly from `(grid=13×17, tile=5×5, stride=4)` and mapping only live-verified `DONE` PUBs:
- **Round 1 regions covered by live IBM jobs:** `221 / 221` (100.0%)
- **Round 2 regions covered by live IBM jobs:** `221 / 221` (100.0%)
- **Intersection (both Fusion-Move rounds):** `221 / 221` (100.0%)
- **Important Terminology Clarification (for v2):** While **100% of the 221 superpixels** (and thus all 349,920 pixels via superpixel membership) were covered by real QPU circuits, the **25 binary QPU variables per circuit represent superpixels, not individual pixels**. v2 reports must explicitly distinguish *pixel coverage*, *superpixel/region variable coverage*, *circuit coverage*, and *QPU execution coverage*.

---

## 3. Independent Recomputation of Metrics, Masks, Energies & Breakdown

Recomputed from raw Middlebury 2014 `disp0.pfm`, `calib.txt`, and saved v1 `.npy` maps on `Motorcycle` (`720×486`, `D=80`):
- **Ground-Truth Mask Consistency:** **100% identical** across all 8 saved disparity maps (`340,043` valid GT pixels = `97.18%`, `0` NaN/Inf predictions in any method).
- **Discrepancies vs. v1 Reported Tables:** **`0`** (all MAE, Bad-2px %, Depth MAE, and Pixel Energy values match to `≤ 1e-4`).

Extended breakdown (adding non-occluded, left-occlusion strip, boundary pixels `|∇GT| > 1.5 px`, `Bad-3px`, and `Depth RMSE`):

| Method | All MAE | Non-Occ MAE | Left-Occ MAE | Boundary MAE | Bad-1px | Bad-2px | Bad-3px | Depth MAE | Depth RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU StereoSGBM | 1.939 px | 1.900 px | 3.14 px | 5.92 px | 24.48% | 10.90% | 9.88% | 0.1123 m | 0.3598 m |
| CUDA AD-Census SGM | **1.136 px** | **1.150 px** | **0.69 px** | **3.74 px** | **12.50%** | **6.49%** | **5.74%** | **0.0689 m** | **0.2658 m** |
| Hybrid Classical SA (raw) | 3.809 px | 3.814 px | 3.66 px | 6.36 px | 55.43% | 36.55% | 29.02% | 0.1731 m | 0.4159 m |
| Hybrid Classical SA (ref) | 3.070 px | 3.046 px | 3.81 px | 5.80 px | 30.89% | 22.22% | 20.01% | 0.1568 m | 0.4070 m |
| Hybrid QAOA Ideal (ref) | 3.072 px | 3.048 px | 3.81 px | 5.78 px | 31.11% | 22.43% | 20.09% | 0.1569 m | 0.4066 m |
| Hybrid QAOA Noisy (ref) | 3.051 px | 3.026 px | 3.81 px | 5.77 px | 30.88% | 22.26% | 19.98% | 0.1563 m | 0.4055 m |
| Hybrid IBM QPU (raw) | 3.811 px | 3.816 px | 3.66 px | 6.36 px | 55.66% | 36.80% | 29.27% | 0.1734 m | 0.4155 m |
| Hybrid IBM QPU (ref) | 3.076 px | 3.052 px | 3.81 px | 5.81 px | 31.26% | 22.54% | 20.37% | 0.1570 m | 0.4065 m |

---

## 4. Audit Findings & Identified v1 Limitations to Fix in v2

1. **Finding 1 — Runtime Attribution Bug in v1 `phase5_ibm_qpu_summary.json`:**
   - Because IBM Runtime billing (`job.usage()`) took a few seconds to finalize after `job.result()` returned on 7/8 batches, `ibm_hardware.py` temporarily fell back to `wall_roundtrip_ms` inside `timings_ms["optimization_ms"]` (`57.285 s`), conflating billed QPU time (`28.0 s`) with cloud/queue latency (`33.28 s`).
   - **Fix in v2:** Extract exact `timestamps["running"] -> timestamps["finished"]` execution window AND poll finalized `job.usage()` / `job.metrics()["usage"]` so `qpu_billed_s`, `qpu_active_window_s`, `cloud_queue_s`, and `transpile_s` are strictly separated in every summary JSON.

2. **Finding 2 — Non-Comparable Spatial Representations & Missing LRC Occlusion Handling in v1 Hybrid:**
   - CUDA SGM solved `349,920` pixel variables with **dual-view Left-Right Consistency (LRC)** (`left-occ MAE = 0.69 px`, `boundary MAE = 3.74 px`), whereas v1 Hybrid solved only `221` coarse superpixels (~1,583 px/region) using single-view left costs without LRC confidence weighting (`non-occ MAE = 3.05 px`, `left-occ MAE = 3.81 px`, `boundary MAE = 5.81 px`).
   - **Fix in v2:** (a) Present **two explicit comparisons** (End-to-End Practical System Comparison AND Controlled Same-Representation QUBO Comparison); (b) Upgrade the quantum stereo formulation to **higher-resolution hierarchical coarse-to-fine superpixels** (~3.5×–4.7× more spatial variables) with **LRC confidence-weighted MRF unary terms** and **local slanted-plane surface recovery**!

3. **Finding 3 — 3D Point Cloud & Mesh Geometric Audit (vs. Ground-Truth 3D Cloud):**

| Method (v1 Motorcycle) | Clean Points | Mesh Triangles | Median 3D Err | Mean 3D Err | Chamfer L1 | Within 50 mm of GT | Bridging Tris (>10 cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU StereoSGBM | 318,747 | 635,996 | 5.7 mm | 14.5 mm | 15.7 mm | 94.8% | **0** |
| CUDA AD-Census SGM | 317,365 | 615,966 | **5.5 mm** | **11.6 mm** | **10.5 mm** | **97.1%** | **0** |
| Hybrid QAOA Ideal | 288,728 | 537,585 | 7.7 mm | 19.9 mm | 20.0 mm | 88.3% | **0** |
| **Hybrid IBM QPU (`ibm_kingston`)** | **288,424** | **536,745** | **7.7 mm** | **20.0 mm** | **20.1 mm** | **88.0%** | **0** |

   - **Good:** Zero non-finite coordinates, zero false occlusion-bridging triangles (`>10 cm`), and `7.7 mm` median 3D geometric accuracy on real QPU.
   - **Room for improvement in v2:** Higher-resolution fine superpixels + LRC occlusion handling will reduce the ~29,000 missing boundary points (`288k → ~310k+`) and cut v1's `20.1 mm` Chamfer error substantially!
