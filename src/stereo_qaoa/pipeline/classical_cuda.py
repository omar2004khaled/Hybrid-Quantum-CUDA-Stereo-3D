"""Approach B: Native CUDA-Accelerated Stereo Pipeline (RTX 3060 sm_86)."""

from __future__ import annotations

import time

import numpy as np

from stereo_qaoa.pipeline.classical_cpu import StereoRunResult
from stereo_qaoa.pipeline.cuda_backend import get_gpu_device_info, run_sgm_stereo_cuda


def run_cuda_sgm(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    num_disp: int,
    lambda_ad: float = 15.0,
    lambda_census: float = 20.0,
    lambda_grad: float = 12.0,
    agg_radius: int = 3,
    sigma_s: float = 3.5,
    sigma_c: float = 18.0,
    sgm_P1: float = 0.08,
    sgm_P2: float = 0.45,
    edge_scale: float = 0.06,
    lrc_thresh: float = 1.5,
    warmup: bool = True,
) -> StereoRunResult:
    """Run Approach B: genuine native CUDA (.cu) stereo matching & 8-dir SGM optimization."""
    gpu_info = get_gpu_device_info()

    # Optional tiny warmup so CUDA context creation isn't misattributed to kernel runtime
    if warmup:
        tiny = np.zeros((32, 32, 3), dtype=np.uint8)
        run_sgm_stereo_cuda(tiny, tiny, 16)

    t0 = time.perf_counter()
    disp, conf, valid_mask, tel = run_sgm_stereo_cuda(
        left_bgr=left_bgr,
        right_bgr=right_bgr,
        num_disp=num_disp,
        lambda_ad=lambda_ad,
        lambda_census=lambda_census,
        lambda_grad=lambda_grad,
        agg_radius=agg_radius,
        sigma_s=sigma_s,
        sigma_c=sigma_c,
        sgm_P1=sgm_P1,
        sgm_P2=sgm_P2,
        edge_scale=edge_scale,
        lrc_thresh=lrc_thresh,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    comm_ms = max(0.0, wall_ms - tel["gpu_kernel_total_ms"])

    return StereoRunResult(
        method="CUDA_AD_Census_SGM",
        disparity=disp,
        valid_mask=valid_mask,
        timings_ms={
            "preprocess_ms": 0.0,  # fused on GPU inside cost stage (BGR->Gray, Sobel, Census)
            "cost_ms": round(tel["gpu_cost_ms"], 3),
            "optimization_ms": round(tel["gpu_opt_ms"], 3),
            "communication_ms": round(comm_ms, 3),
            "postprocess_ms": round(tel["gpu_post_ms"], 3),
            "total_ms": round(wall_ms, 3),
        },
        extra={
            "gpu_device": gpu_info.device_name,
            "compute_capability": gpu_info.compute_capability,
            "gpu_kernel_total_ms": round(tel["gpu_kernel_total_ms"], 3),
            "peak_alloc_vram_mb": round(tel["peak_alloc_vram_mb"], 2),
            "nvml_peak_util_pct": round(tel["nvml_peak_util_pct"], 1),
            "nvml_mean_util_pct": round(tel["nvml_mean_util_pct"], 1),
            "nvml_peak_mem_mb": round(tel["nvml_peak_mem_mb"], 1),
            "valid_lrc_pct": round(float(valid_mask.mean() * 100.0), 2),
            "mean_confidence": round(float(conf.mean()), 4),
        },
    )
