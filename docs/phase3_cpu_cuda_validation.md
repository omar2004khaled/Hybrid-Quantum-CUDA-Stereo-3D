# Phase 3 Report — Classical CPU vs. Native CUDA Stereo Validation

## 1. Native CUDA Verification (`stereo_cuda.dll`, `sm_86`)

All 5 unit tests in `tests/test_pfm_and_calib.py` and `tests/test_cuda_kernels.py` pass (`5 passed in 0.28s`). Comparing our pure CPU reference implementation (`compute_cost_volume_cpu_reference`) against our compiled native CUDA kernel (`cuda_compute_cost_volume` on RTX 3060 Laptop GPU) yields **exact float32 agreement** (`mean abs diff = 3.9e-8 to 1.1e-7`) with massive GPU acceleration:

| Scene | Resolution (`W×H`, `D`) | CPU AD-Census Cost | CUDA Kernel Cost | GPU Speedup | Mean \|CPU−CUDA\| |
|---|---|---:|---:|---:|---:|
| Motorcycle | `720×486`, `D=80` | 5,900.5 ms | **11.30 ms** | **522.3×** | `1.07e-7` |
| Vintage | `720×476`, `D=192` | 11,074.5 ms | **180.88 ms** | **61.2×** | `5.41e-8` |
| Adirondack | `720×497`, `D=80` | 5,185.8 ms | **11.19 ms** | **463.3×** | `3.93e-8` |

## 2. End-to-End Classical CPU vs. Native CUDA Stereo Results

Evaluated on identical rectified inputs and identical disparity ranges (`outputs/phase3_cpu_cuda/phase3_summary.json`):

| Scene | Method | Disparity MAE | Bad-2px % | Depth MAE | Unified Energy / px | Wall Time | GPU Kernel Time | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Motorcycle** | CPU StereoSGBM | 1.939 px | 10.90% | 0.1123 m | 0.3393 | 1,310.6 ms | — | — |
| **Motorcycle** | **CUDA AD-Census SGM** | **1.136 px** | **6.49%** | **0.0689 m** | **0.3198** | **342.7 ms** | 290.5 ms | 340.1 MB |
| **Vintage** | CPU StereoSGBM | 5.852 px | 40.98% | 0.1854 m | 0.3824 | 1,074.5 ms | — | — |
| **Vintage** | **CUDA AD-Census SGM** | **1.942 px** | **19.18%** | **0.0579 m** | **0.3114** | **464.1 ms** | 372.0 ms | 772.3 MB |
| **Adirondack** | CPU StereoSGBM | 2.643 px | 14.62% | 0.0827 m | 0.3853 | 1,118.6 ms | — | — |
| **Adirondack** | **CUDA AD-Census SGM** | **1.513 px** | **7.88%** | **0.0432 m** | **0.3642** | **339.0 ms** | 275.2 ms | 347.8 MB |

Key findings:
- Native CUDA AD-Census 8-direction SGM outperforms OpenCV CPU `StereoSGBM` across **every scene and every metric**: **41%–67% lower disparity MAE**, **40%–53% fewer bad-2px errors**, lower unified MRF energy, and **2.3×–3.8× faster end-to-end wall time** (using only 340–772 MB of the RTX 3060's 6,144 MB VRAM).
- Visual disparity & error comparisons are archived in `outputs/phase3_cpu_cuda/{Motorcycle,Vintage,Adirondack}_cpu_vs_cuda.png`.
