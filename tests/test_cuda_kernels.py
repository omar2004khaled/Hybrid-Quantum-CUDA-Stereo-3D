"""Unit tests verifying native CUDA kernels against pure CPU reference implementations."""

import numpy as np
from stereo_qaoa.pipeline.classical_cpu import compute_cost_volume_cpu_reference
from stereo_qaoa.pipeline.cuda_backend import (
    aggregate_region_costs_cuda,
    compute_cost_volume_cuda,
    get_gpu_device_info,
    guided_refine_disparity_cuda,
    run_sgm_stereo_cuda,
)


def test_cuda_device_available() -> None:
    info = get_gpu_device_info()
    assert "RTX" in info.device_name or "NVIDIA" in info.device_name or len(info.device_name) > 0
    assert info.total_vram_mb > 1000.0


def test_cuda_cost_volume_matches_cpu_reference() -> None:
    rng = np.random.default_rng(123)
    H, W, D = 48, 64, 16
    left = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    # Create synthetic shifted right image with known disparity = 5
    right = np.roll(left, shift=-5, axis=1)

    cost_cpu, _ = compute_cost_volume_cpu_reference(left, right, D, agg_radius=2)
    cost_gpu, _, gpu_ms, peak_mb = compute_cost_volume_cuda(left, right, D, agg_radius=2)

    assert gpu_ms > 0.0
    assert peak_mb > 0.0
    assert cost_cpu.shape == cost_gpu.shape
    max_diff = float(np.max(np.abs(cost_cpu - cost_gpu)))
    mean_diff = float(np.mean(np.abs(cost_cpu - cost_gpu)))
    assert mean_diff < 1e-3, f"CPU vs CUDA cost volume mean diff too high: {mean_diff}"
    assert max_diff < 5e-3, f"CPU vs CUDA cost volume max diff too high: {max_diff}"

    # Interior pixels should clearly select disparity 5
    interior_best = np.argmin(cost_gpu[6:-6, 10:-10, :], axis=2)
    assert float((interior_best == 5).mean()) > 0.95


def test_cuda_sgm_and_region_kernels() -> None:
    rng = np.random.default_rng(7)
    H, W, D = 64, 96, 32
    left = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    # Smooth gradient + texture shifted by disparity 9
    right = np.roll(left, shift=-9, axis=1)
    disp, conf, valid, tel = run_sgm_stereo_cuda(left, right, D)
    assert disp.shape == (H, W)
    assert tel["gpu_kernel_total_ms"] > 0.0
    interior = disp[8:-8, 16:-16]
    assert abs(float(np.median(interior)) - 9.0) < 0.6

    # Region aggregation kernel check
    cost_vol, _, _, _ = compute_cost_volume_cuda(left, right, D, agg_radius=2)
    labels = np.zeros((H, W), dtype=np.int32)
    labels[:, W // 2 :] = 1
    reg_costs, reg_counts, ms = aggregate_region_costs_cuda(cost_vol, labels, 2)
    assert ms >= 0.0
    assert int(reg_counts.sum()) == H * W
    assert np.allclose(reg_costs[0], cost_vol[:, : W // 2, :].mean(axis=(0, 1)), atol=1e-4)

    # Guided narrow-band refinement check
    prior = np.full((H, W), 8.0, dtype=np.float32)
    ref, ref_ms = guided_refine_disparity_cuda(cost_vol, left, prior, half_band=3, prior_weight=0.005)
    assert ref_ms >= 0.0
    assert abs(float(np.median(ref[8:-8, 16:-16])) - 9.0) < 0.7
