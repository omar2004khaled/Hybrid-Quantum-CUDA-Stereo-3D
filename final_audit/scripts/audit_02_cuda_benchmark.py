"""Phase 2: Independent Native CUDA Audit & Synchronized Multi-Repetition CPU vs GPU Benchmarks.

Verifies:
  - GPU hardware & compiled CUDA DLL (sm_86)
  - Exact numerical parity: CPU AD-Census reference vs CUDA AD-Census kernel across all 4 scenes
  - Fair synchronized multi-rep benchmarks (warm-up + timed reps, mean ± std, median):
      1. Identical algorithm: CPU AD-Census vs CUDA AD-Census (both wall-with-PCIe & GPU-kernel-only)
      2. End-to-end classical stereo: OpenCV CPU StereoSGBM vs Native CUDA 8-Dir SGM (cold & warm)
      3. Active NVML GPU utilization & VRAM under sustained 20-rep GPU load
      4. Exact GPU vs CPU timing attribution inside the Hybrid Quantum pipeline
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from stereo_qaoa.pipeline.classical_cpu import compute_cost_volume_cpu_reference, run_cpu_sgbm
from stereo_qaoa.pipeline.cuda_backend import (
    NVMLMonitor,
    aggregate_region_costs_cuda,
    backproject_3d_cuda,
    compute_cost_volume_cuda,
    get_gpu_device_info,
    guided_refine_disparity_cuda,
    run_sgm_stereo_cuda,
)
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.quantum.qubo import build_lattice_superpixels
from stereo_qaoa.quantum.v2_hierarchical import aggregate_lrc_weighted_region_costs, compute_local_lrc_weights


def _stats(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean_ms": round(float(a.mean()), 3),
        "std_ms": round(float(a.std(ddof=1) if len(a) > 1 else 0.0), 3),
        "median_ms": round(float(np.median(a)), 3),
        "min_ms": round(float(a.min()), 3),
        "max_ms": round(float(a.max()), 3),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "final_audit" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = yaml.safe_load((root / "configs/datasets_v2.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))
    cv_p = exp_cfg["cost_volume"]
    sgm_p = exp_cfg["cuda_sgm"]
    cpu_p = exp_cfg["cpu_sgbm"]

    gpu_info = get_gpu_device_info()
    print(f"=== PHASE 2 CUDA AUDIT: {gpu_info.device_name} (CC {gpu_info.compute_capability}, {gpu_info.total_vram_mb:.0f} MiB) ===")

    scene_results = {}
    cold_sgm_recorded = False

    for sc in ds_cfg["scenes"]:
        sid = sc["id"]
        scene = load_and_preprocess_scene(
            sid, sc["dataset"], root / sc["dir"], int(ds_cfg["target_width"]),
            sc["left"], sc["right"], sc["disp_gt"], sc["calib"], sc["baseline_unit"],
        )
        H, W = scene.left_rect.shape[:2]
        D = scene.num_disp
        print(f"\n--- Scene: {sid} ({W}x{H}, D={D}) ---")

        # 0. Cold first-call SGM timing (only on first scene before any CUDA call in process)
        cold_wall_ms = None
        if not cold_sgm_recorded:
            _, _, _, tel_cold = run_sgm_stereo_cuda(scene.left_rect, scene.right_rect, D, **cv_p, **sgm_p)
            cold_wall_ms = round(float(tel_cold["wall_ms"]), 3)
            cold_sgm_recorded = True

        # 1. Exact numerical parity: CPU AD-Census reference vs CUDA AD-Census (identical algorithm!)
        cpu_cv_times = []
        cost_cpu = None
        for rep in range(3):
            c_ref, t_cpu_ms = compute_cost_volume_cpu_reference(scene.left_rect, scene.right_rect, D, **cv_p)
            cpu_cv_times.append(t_cpu_ms)
            if cost_cpu is None:
                cost_cpu = c_ref

        # Warm-up CUDA cost volume (2 reps) then 10 synchronized timed reps
        for _ in range(2):
            compute_cost_volume_cuda(scene.left_rect, scene.right_rect, D, compute_right=False, **cv_p)

        cuda_cv_wall_times = []
        cuda_cv_kernel_times = []
        cost_gpu = None
        cv_vram_mb = 0.0
        for rep in range(10):
            t0 = time.perf_counter()
            c_g, _, k_ms, vram_mb = compute_cost_volume_cuda(scene.left_rect, scene.right_rect, D, compute_right=False, **cv_p)
            w_ms = (time.perf_counter() - t0) * 1000.0
            cuda_cv_wall_times.append(w_ms)
            cuda_cv_kernel_times.append(k_ms)
            cv_vram_mb = max(cv_vram_mb, vram_mb)
            if cost_gpu is None:
                cost_gpu = c_g

        diff = np.abs(cost_cpu - cost_gpu)
        parity = {
            "mean_abs_diff": float(f"{float(diff.mean()):.3e}"),
            "max_abs_diff": float(f"{float(diff.max()):.3e}"),
            "p99_abs_diff": float(f"{float(np.percentile(diff, 99)):.3e}"),
            "exact_parity_lt_1e5": bool(float(diff.mean()) < 1e-5),
        }

        # 2. Fair Multi-Rep Synchronized End-to-End: CPU StereoSGBM vs Native CUDA 8-Dir SGM
        # Warm-up 2 reps + 10 timed reps
        for _ in range(2):
            run_cpu_sgbm(scene.left_rect, scene.right_rect, D, **cpu_p)
            run_sgm_stereo_cuda(scene.left_rect, scene.right_rect, D, **cv_p, **sgm_p)

        cpu_sgbm_wall, cpu_sgbm_opt, cpu_sgbm_post = [], [], []
        for _ in range(10):
            r_cpu = run_cpu_sgbm(scene.left_rect, scene.right_rect, D, **cpu_p)
            cpu_sgbm_wall.append(r_cpu.timings_ms["total_ms"])
            cpu_sgbm_opt.append(r_cpu.timings_ms["optimization_ms"])
            cpu_sgbm_post.append(r_cpu.timings_ms["postprocess_ms"])

        cuda_sgm_wall, cuda_sgm_k_tot, cuda_sgm_k_cost, cuda_sgm_k_opt, cuda_sgm_k_post, cuda_sgm_pcie = [], [], [], [], [], []
        sgm_vram_mb = 0.0
        disp_cuda = None
        for _ in range(10):
            d_c, _, _, tel = run_sgm_stereo_cuda(scene.left_rect, scene.right_rect, D, **cv_p, **sgm_p)
            cuda_sgm_wall.append(tel["wall_ms"])
            cuda_sgm_k_tot.append(tel["gpu_kernel_total_ms"])
            cuda_sgm_k_cost.append(tel["gpu_cost_ms"])
            cuda_sgm_k_opt.append(tel["gpu_opt_ms"])
            cuda_sgm_k_post.append(tel["gpu_post_ms"])
            cuda_sgm_pcie.append(max(0.0, tel["wall_ms"] - tel["gpu_kernel_total_ms"]))
            sgm_vram_mb = max(sgm_vram_mb, tel["peak_alloc_vram_mb"])
            if disp_cuda is None:
                disp_cuda = d_c

        # Sustained 20-rep GPU burst with NVML polling to observe live hardware SM utilization & VRAM!
        nvml_burst = {}
        if sid == "Motorcycle":
            with NVMLMonitor(interval_s=0.01) as mon:
                for _ in range(20):
                    run_sgm_stereo_cuda(scene.left_rect, scene.right_rect, D, **cv_p, **sgm_p)
            nvml_burst = {
                "sustained_20rep_peak_gpu_util_pct": mon.peak_util_pct,
                "sustained_20rep_mean_gpu_util_pct": round(mon.mean_util_pct, 1),
                "sustained_20rep_peak_vram_mb": round(mon.peak_mem_mb, 1),
                "nvml_samples": mon.samples,
            }

        # 3. Audit exact CUDA vs CPU breakdown inside the Hybrid Quantum branch!
        t0 = time.perf_counter()
        cL, cR, k_dual_ms, dual_vram_mb = compute_cost_volume_cuda(scene.left_rect, scene.right_rect, D, compute_right=True, **cv_p)
        dual_wall_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        lrc_m, _ = compute_local_lrc_weights(cL, cR, lrc_thresh=2.0)
        lrc_cpu_ms = (time.perf_counter() - t0) * 1000.0

        fine_g = build_lattice_superpixels(scene.left_rect, grid_rows=29, grid_cols=37, compactness=14.0, sigma_color=25.0)
        t0 = time.perf_counter()
        _, _, reg_kernel_ms = aggregate_region_costs_cuda(cL, fine_g.labels, fine_g.num_regions)
        reg_raw_wall_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _, _, reg_lrc_reported_ms = aggregate_lrc_weighted_region_costs(cL, fine_g, lrc_mask=lrc_m)
        reg_lrc_wall_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _, ref_k_ms = guided_refine_disparity_cuda(cL, scene.left_rect, disp_cuda, half_band=4, prior_weight=0.008)
        ref_wall_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _, bp_k_ms = backproject_3d_cuda(disp_cuda, scene.calib, min_disp=1.0)
        bp_wall_ms = (time.perf_counter() - t0) * 1000.0

        sp_cv_wall = float(np.mean(cpu_cv_times) / np.mean(cuda_cv_wall_times))
        sp_cv_kernel = float(np.mean(cpu_cv_times) / np.mean(cuda_cv_kernel_times))
        sp_e2e_wall = float(np.mean(cpu_sgbm_wall) / np.mean(cuda_sgm_wall))
        sp_e2e_kernel = float(np.mean(cpu_sgbm_wall) / np.mean(cuda_sgm_k_tot))

        scene_results[sid] = {
            "resolution": [W, H],
            "num_disp": D,
            "cold_first_call_sgm_wall_ms": cold_wall_ms,
            "parity_cpu_vs_cuda_ad_census": parity,
            "ad_census_identical_algorithm": {
                "cpu_reference": _stats(cpu_cv_times),
                "cuda_wall_incl_pcie": _stats(cuda_cv_wall_times),
                "cuda_gpu_kernel_only": _stats(cuda_cv_kernel_times),
                "speedup_wall_vs_cpu": round(sp_cv_wall, 2),
                "speedup_kernel_vs_cpu": round(sp_cv_kernel, 2),
                "peak_alloc_vram_mb": round(cv_vram_mb, 2),
            },
            "end_to_end_classical_stereo": {
                "cpu_sgbm_wall": _stats(cpu_sgbm_wall),
                "cpu_sgbm_opt_only": _stats(cpu_sgbm_opt),
                "cpu_sgbm_post_only": _stats(cpu_sgbm_post),
                "cuda_sgm_wall": _stats(cuda_sgm_wall),
                "cuda_sgm_kernel_total": _stats(cuda_sgm_k_tot),
                "cuda_sgm_kernel_cost": _stats(cuda_sgm_k_cost),
                "cuda_sgm_kernel_opt": _stats(cuda_sgm_k_opt),
                "cuda_sgm_kernel_post": _stats(cuda_sgm_k_post),
                "cuda_sgm_pcie_and_alloc": _stats(cuda_sgm_pcie),
                "speedup_e2e_wall_vs_cpu_sgbm": round(sp_e2e_wall, 2),
                "speedup_kernel_vs_cpu_sgbm": round(sp_e2e_kernel, 2),
                "peak_alloc_vram_mb": round(sgm_vram_mb, 2),
            },
            "hybrid_branch_cuda_audit_ms": {
                "dual_cost_vol_gpu_kernel_ms": round(k_dual_ms, 3),
                "dual_cost_vol_wall_incl_pcie_ms": round(dual_wall_ms, 3),
                "dual_cost_vol_vram_mb": round(dual_vram_mb, 2),
                "lrc_wta_cpu_numpy_ms": round(lrc_cpu_ms, 3),
                "region_agg_pure_gpu_kernel_ms": round(reg_kernel_ms, 3),
                "region_agg_pure_wall_ms": round(reg_raw_wall_ms, 3),
                "region_agg_lrc_wrapper_total_wall_ms": round(reg_lrc_wall_ms, 3),
                "guided_refine_gpu_kernel_ms": round(ref_k_ms, 3),
                "guided_refine_wall_incl_pcie_ms": round(ref_wall_ms, 3),
                "backproject_3d_gpu_kernel_ms": round(bp_k_ms, 3),
                "backproject_3d_wall_incl_pcie_ms": round(bp_wall_ms, 3),
            },
            "nvml_sustained_burst": nvml_burst if nvml_burst else None,
        }
        print(
            f"  Parity mean_diff={parity['mean_abs_diff']:.2e} | "
            f"AD-Census Speedup: {sp_cv_wall:.1f}x wall ({sp_cv_kernel:.1f}x kernel) | "
            f"E2E SGM vs CPU SGBM: {sp_e2e_wall:.2f}x wall ({np.mean(cpu_sgbm_wall):.1f}ms vs {np.mean(cuda_sgm_wall):.1f}ms, kernel={np.mean(cuda_sgm_k_tot):.1f}ms)"
        )

    out = {
        "gpu_device": {
            "name": gpu_info.device_name,
            "compute_capability": gpu_info.compute_capability,
            "total_vram_mb": gpu_info.total_vram_mb,
            "free_vram_mb": gpu_info.free_vram_mb,
        },
        "scenes": scene_results,
    }
    (out_dir / "phase2_cuda_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 CUDA audit to {out_dir / 'phase2_cuda_audit.json'}")


if __name__ == "__main__":
    main()
