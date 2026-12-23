"""Unit tests for v2 hierarchical coarse-to-fine confidence-weighted QUBO & slanted-plane recovery."""

import numpy as np

from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.quantum.exact_and_classical_qubo import solve_qubo_exact
from stereo_qaoa.quantum.qubo import build_lattice_superpixels
from stereo_qaoa.quantum.v2_hierarchical import (
    ScaleSpec,
    aggregate_lrc_weighted_region_costs,
    build_weighted_fusion_tile_qubo,
    compute_local_lrc_weights,
    compute_weighted_region_mrf_energy,
    fit_local_slanted_planes,
    run_v2_hierarchical_stereo,
)


def test_weighted_fusion_qubo_matches_mrf_energy_exactly() -> None:
    rng = np.random.default_rng(31)
    img = rng.integers(0, 256, size=(60, 80, 3), dtype=np.uint8)
    graph = build_lattice_superpixels(img, grid_rows=3, grid_cols=3)
    reg_costs = rng.uniform(0.05, 0.95, size=(9, 16)).astype(np.float32)
    u_w = rng.uniform(0.15, 1.0, size=9).astype(np.float32)
    c0 = rng.integers(1, 15, size=9, dtype=np.int32)
    c1 = rng.integers(1, 15, size=9, dtype=np.int32)
    nodes = np.arange(9, dtype=np.int32)

    for ptype in ("truncated_linear", "huber_truncated"):
        qubo = build_weighted_fusion_tile_qubo(nodes, c0, c1, c0, reg_costs, u_w, graph, 0.08, 8.0, penalty_type=ptype)
        ex = solve_qubo_exact(qubo)
        # Check exact equality on 20 random bitstrings AND at exact optimum
        for x in [ex.best_x] + [rng.integers(0, 2, size=9, dtype=np.uint8) for _ in range(20)]:
            e_q = qubo.evaluate(x)
            d = np.where(x == 1, c1, c0).astype(np.float64)
            e_m, _, _ = compute_weighted_region_mrf_energy(d, reg_costs, u_w, graph, 0.08, 8.0, penalty_type=ptype)
            assert abs(e_q - e_m) < 1e-6, f"{ptype}: QUBO {e_q} != MRF {e_m}"


def test_v2_hierarchical_coarse_to_fine_pipeline() -> None:
    rng = np.random.default_rng(77)
    H, W, D = 96, 128, 32
    bg = rng.integers(30, 220, size=(H, W, 3), dtype=np.uint8)
    fg = rng.integers(40, 240, size=(H, W, 3), dtype=np.uint8)
    left = bg.copy()
    right = np.roll(bg, shift=-5, axis=1)
    left[24:72, 36:92] = fg[24:72, 36:92]
    right[24:72, 36 - 14 : 92 - 14] = fg[24:72, 36:92]

    cost_L, cost_R, gpu_ms, _ = compute_cost_volume_cuda(left, right, D, compute_right=True)
    lrc_mask, _ = compute_local_lrc_weights(cost_L, cost_R, lrc_thresh=2.0)
    assert lrc_mask.shape == (H, W)
    assert float(lrc_mask.mean()) > 0.4

    scales = [
        ScaleSpec("coarse", 5, 5, 3, 3, 2, 2, rounds=1, lam_reg=0.06),
        ScaleSpec("fine", 9, 9, 5, 5, 4, 4, rounds=1, lam_reg=0.06),
    ]
    res = run_v2_hierarchical_stereo(
        scene_id="synth_hier",
        left_bgr=left,
        right_bgr=right,
        num_disp=D,
        scales=scales,
        solver_mode="qaoa_ideal",
        cost_L_precomputed=cost_L,
        cost_R_precomputed=cost_R,
        cost_gpu_ms_precomputed=gpu_ms,
        shots=256,
    )
    assert res.coarse_regions_total == 25 and res.coarse_regions_optimized == 25
    assert res.fine_regions_total == 81 and res.fine_regions_optimized == 81
    assert res.fine_energy_final <= res.fine_energy_init + 1e-6
    # Verify interior foreground center recovers ~14 px disparity
    assert abs(float(np.median(res.refined_disparity[36:60, 50:78])) - 14.0) < 1.5
