"""Full-Image Hybrid CUDA + Quantum (or Classical QUBO) Stereo Reconstruction Orchestrator."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from stereo_qaoa.pipeline.cuda_backend import (
    aggregate_region_costs_cuda,
    compute_cost_volume_cuda,
    guided_refine_disparity_cuda,
)
from stereo_qaoa.pipeline.energy import compute_region_mrf_energy
from stereo_qaoa.quantum.exact_and_classical_qubo import solve_qubo_icm, solve_qubo_sa
from stereo_qaoa.quantum.qaoa_solver import (
    QAOARunResult,
    build_heron_like_noise_model,
    build_qaoa_circuit,
    decode_counts_to_qubo,
    optimize_p1_qaoa_angles,
    run_qaoa_aer,
)
from stereo_qaoa.quantum.qubo import (
    LatticeRegionGraph,
    OverlappingTile,
    QUBOProblem,
    build_fusion_move_tile_qubo,
    build_lattice_superpixels,
    build_neighbor_consensus_proposal,
    build_overlapping_tiles,
    extract_candidate_modes,
)


@dataclass
class HybridStereoResult:
    method: str
    scene_id: str
    raw_region_disparity: np.ndarray     # (H, W) piecewise superpixel disparity (pre-refinement)
    refined_disparity: np.ndarray        # (H, W) after CUDA +-3px narrow-band subpixel refinement
    region_disparities: np.ndarray       # (N_regions,) integer disparities
    region_energy_init: float
    region_energy_final: float
    region_matching_final: float
    region_smoothness_final: float
    total_regions: int
    regions_optimized_by_solver: int     # must equal total_regions (100% full-image coverage!)
    tiles_count: int
    fusion_rounds: int
    timings_ms: dict[str, float]
    round_logs: list[dict] = field(default_factory=list)
    hardware_jobs: list[dict] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


BatchQUBOSolverFn = Callable[
    [list[tuple[OverlappingTile, QUBOProblem]], int, int],
    tuple[list[tuple[np.ndarray, float, dict]], dict],
]


def _make_classical_batch_solver(mode: str, seed: int) -> BatchQUBOSolverFn:
    def _solve(batch: list[tuple[OverlappingTile, QUBOProblem]], round_idx: int, color_idx: int):
        results = []
        t0 = time.perf_counter()
        for tile, qubo in batch:
            if mode == "classical_sa":
                sol = solve_qubo_sa(qubo, num_reads=24, num_sweeps=220, seed=seed + round_idx * 100 + tile.tile_id)
            else:
                sol = solve_qubo_icm(qubo)
            results.append((sol.best_x, sol.best_energy, {"runtime_ms": sol.runtime_ms}))
        batch_meta = {"batch_exec_ms": (time.perf_counter() - t0) * 1000.0, "comm_ms": 0.0}
        return results, batch_meta

    return _solve


def _make_aer_batch_solver(
    noisy: bool,
    reps: int,
    shots: int,
    seed: int,
    noise_model=None,
) -> BatchQUBOSolverFn:
    nm = noise_model if (noisy and noise_model is not None) else (build_heron_like_noise_model() if noisy else None)

    def _solve(batch: list[tuple[OverlappingTile, QUBOProblem]], round_idx: int, color_idx: int):
        results = []
        opt_ms_tot = 0.0
        exec_ms_tot = 0.0
        dec_ms_tot = 0.0
        for tile, qubo in batch:
            res: QAOARunResult = run_qaoa_aer(
                qubo=qubo,
                reps=reps,
                shots=shots,
                noisy=noisy,
                noise_model=nm,
                seed=seed + round_idx * 100 + tile.tile_id,
            )
            opt_ms_tot += res.angle_opt_ms
            exec_ms_tot += res.exec_ms
            dec_ms_tot += res.decode_ms
            results.append(
                (
                    res.best_x,
                    res.best_energy,
                    {
                        "mean_energy": res.mean_energy,
                        "analytical_expected_energy": res.analytical_expected_energy,
                        "circuit_depth": res.circuit_depth,
                        "two_qubit_gates": res.two_qubit_gates,
                        "feasible_shot_pct": res.feasible_shot_pct,
                        "angle_opt_ms": res.angle_opt_ms,
                        "exec_ms": res.exec_ms,
                    },
                )
            )
        batch_meta = {
            "batch_exec_ms": exec_ms_tot,
            "angle_opt_ms": opt_ms_tot,
            "decode_ms": dec_ms_tot,
            "comm_ms": 0.0,
        }
        return results, batch_meta

    return _solve


def run_hybrid_stereo_pipeline(
    scene_id: str,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    num_disp: int,
    solver_mode: str = "qaoa_ideal",
    cost_volume_precomputed: Optional[np.ndarray] = None,
    cost_gpu_ms_precomputed: float = 0.0,
    cost_params: Optional[dict] = None,
    grid_rows: int = 13,
    grid_cols: int = 17,
    tile_rows: int = 5,
    tile_cols: int = 5,
    tile_stride_r: int = 4,
    tile_stride_c: int = 4,
    lam_reg: float = 0.045,
    tau_smooth_reg: float = 10.0,
    sigma_color_reg: float = 25.0,
    fusion_rounds: int = 2,
    candidate_min_sep: int = 4,
    qaoa_reps: int = 1,
    shots: int = 1024,
    guided_half_band: int = 3,
    guided_prior_weight: float = 0.008,
    seed: int = 42,
    noise_model=None,
    custom_batch_solver: Optional[BatchQUBOSolverFn] = None,
    method_label: Optional[str] = None,
) -> HybridStereoResult:
    """Execute full-image Hybrid CUDA + QUBO/QAOA stereo optimization.

    Every single region (100% of grid_rows * grid_cols superpixels covering 100% of image pixels)
    is optimized across overlapping tiles with boundary message passing between color batches.
    """
    t_total0 = time.perf_counter()

    # 1. CUDA Full-Resolution Cost Volume
    if cost_volume_precomputed is not None:
        cost_vol = cost_volume_precomputed
        gpu_cost_ms = float(cost_gpu_ms_precomputed)
    else:
        cp = cost_params or {}
        cost_vol, _, gpu_cost_ms, _ = compute_cost_volume_cuda(left_bgr, right_bgr, num_disp, **cp)

    # 2. Edge-Aligned Superpixel Lattice + CUDA Region Cost Aggregation
    t_pre0 = time.perf_counter()
    graph: LatticeRegionGraph = build_lattice_superpixels(
        left_bgr, grid_rows=grid_rows, grid_cols=grid_cols, compactness=14.0, sigma_color=sigma_color_reg
    )
    region_costs, _, gpu_reg_ms = aggregate_region_costs_cuda(cost_vol, graph.labels, graph.num_regions)

    # Neutralize left-border stereo occlusion bias cleanly:
    # For left-border superpixels (where some pixels have x < d and thus paid the 0.85 border penalty),
    # recompute the region mean strictly over in-bounds pixels (x >= d). If fewer than 20% of pixels
    # are in-bounds for disparity d, assign the region's best in-bounds cost (flat neutral prior) so
    # QAOA MRF smoothness resolves the occluded border without falsely favoring d ~ 0.
    H_img, W_img = left_bgr.shape[:2]
    xx_grid = np.broadcast_to(np.arange(W_img, dtype=np.int32)[None, :], (H_img, W_img))
    flat_lbl = graph.labels.ravel()
    region_min_x = np.full(graph.num_regions, W_img, dtype=np.int32)
    np.minimum.at(region_min_x, flat_lbl, xx_grid.ravel())
    for r in range(graph.num_regions):
        if region_min_x[r] < num_disp:
            ys, xs = np.nonzero(graph.labels == r)
            r_cost = cost_vol[ys, xs, :]  # (n_pix, D)
            n_pix = len(xs)
            # In-bounds mask: xs[:, None] >= d[None, :]
            d_arr = np.arange(num_disp, dtype=np.int32)
            inb = xs[:, None] >= d_arr[None, :]
            inb_cnt = inb.sum(axis=0)
            good_d = inb_cnt >= max(1, int(0.20 * n_pix))
            if good_d.any():
                # Exact mean over in-bounds pixels only
                sum_inb = np.where(inb, r_cost, 0.0).sum(axis=0)
                region_costs[r, good_d] = (sum_inb[good_d] / inb_cnt[good_d]).astype(np.float32)
                neutral = float(np.min(region_costs[r, good_d])) + 0.015
                region_costs[r, ~good_d] = neutral

    candidates = extract_candidate_modes(region_costs, graph, top_k=4, min_sep=candidate_min_sep)
    tiles = build_overlapping_tiles(grid_rows, grid_cols, tile_rows, tile_cols, tile_stride_r, tile_stride_c)
    t_pre_ms = (time.perf_counter() - t_pre0) * 1000.0
    gpu_cost_ms += gpu_reg_ms

    # Select batch solver
    if custom_batch_solver is not None:
        batch_solver = custom_batch_solver
    elif solver_mode in ("classical_sa", "classical_icm"):
        batch_solver = _make_classical_batch_solver(solver_mode, seed)
    elif solver_mode == "qaoa_ideal":
        batch_solver = _make_aer_batch_solver(noisy=False, reps=qaoa_reps, shots=shots, seed=seed)
    elif solver_mode == "qaoa_noisy":
        batch_solver = _make_aer_batch_solver(
            noisy=True, reps=qaoa_reps, shots=shots, seed=seed, noise_model=noise_model
        )
    else:
        raise ValueError(f"Unsupported solver_mode: {solver_mode!r}")

    # Initialize global region disparities with CUDA primary mode (cand[:, 0])
    curr_disp = candidates[:, 0].astype(np.int32).copy()
    e_init, _, _ = compute_region_mrf_energy(
        curr_disp.astype(np.float64), region_costs, graph.edges, graph.edge_weights, lam_reg, tau_smooth_reg
    )

    # Group tiles into 4 non-overlapping color classes
    color_groups: dict[int, list[OverlappingTile]] = {0: [], 1: [], 2: [], 3: []}
    for t in tiles:
        color_groups[t.color_batch].append(t)

    visited_regions: set[int] = set()
    round_logs: list[dict] = []
    hardware_jobs: list[dict] = []
    total_opt_ms = 0.0
    total_comm_ms = 0.0
    total_angle_opt_ms = 0.0

    # 3. Multi-Round Full-Image Overlapping Tile Fusion-Move Optimization
    for r_idx in range(fusion_rounds):
        if r_idx == 0:
            # Round 1: primary CUDA mode vs secondary distinct mode / spatial consensus
            cand0 = curr_disp.copy()
            cand1 = candidates[:, 1].copy()
        else:
            # Round 2+: current global solution vs color-weighted neighbor consensus proposal
            cand0 = curr_disp.copy()
            cand1 = build_neighbor_consensus_proposal(curr_disp, graph)

        e_round_start, _, _ = compute_region_mrf_energy(
            curr_disp.astype(np.float64), region_costs, graph.edges, graph.edge_weights, lam_reg, tau_smooth_reg
        )
        tile_records = []

        for color_idx in range(4):
            batch_tiles = color_groups[color_idx]
            if not batch_tiles:
                continue

            # Build exact boundary-coupled Fusion-Move QUBO for every tile in this conflict-free color batch
            batch_qubos: list[tuple[OverlappingTile, QUBOProblem]] = []
            for tile in batch_tiles:
                qubo = build_fusion_move_tile_qubo(
                    tile_nodes=tile.node_ids,
                    cand0=cand0,
                    cand1=cand1,
                    curr_global_disp=curr_disp,
                    region_costs=region_costs,
                    graph=graph,
                    lam_reg=lam_reg,
                    tau_smooth=tau_smooth_reg,
                )
                batch_qubos.append((tile, qubo))

            # Execute batch (either Classical SA/ICM, Ideal Aer, Noisy Aer, or Batched IBM QPU SamplerV2!)
            solutions, batch_meta = batch_solver(batch_qubos, r_idx, color_idx)
            total_opt_ms += float(batch_meta.get("batch_exec_ms", 0.0))
            total_comm_ms += float(batch_meta.get("comm_ms", 0.0))
            total_angle_opt_ms += float(batch_meta.get("angle_opt_ms", 0.0))
            if "ibm_job" in batch_meta:
                hardware_jobs.append(batch_meta["ibm_job"])

            # Apply decoded solutions monotonically to global disparity map (strict overlap coordination)
            for (tile, qubo), (best_x, best_e, s_meta) in zip(batch_qubos, solutions):
                visited_regions.update(tile.node_ids.tolist())
                # Compare proposed tile assignment vs keeping current tile state (x=0) on exact tile energy
                e_stay = qubo.evaluate(np.zeros(qubo.n_vars, dtype=np.uint8))
                accepted = False
                flips = 0
                if best_e < e_stay - 1e-12:
                    for local_i, global_r in enumerate(tile.node_ids):
                        if best_x[local_i] == 1:
                            curr_disp[int(global_r)] = int(cand1[int(global_r)])
                            flips += 1
                    accepted = True

                tile_records.append(
                    {
                        "tile_id": tile.tile_id,
                        "color_batch": color_idx,
                        "n_vars": qubo.n_vars,
                        "e_stay": round(e_stay, 6),
                        "e_best": round(best_e, 6),
                        "delta_e": round(best_e - e_stay, 6),
                        "accepted": accepted,
                        "flips": flips,
                        "non_submodular_edges": qubo.metadata["non_submodular_edges"],
                        **s_meta,
                    }
                )

        e_round_end, m_end, s_end = compute_region_mrf_energy(
            curr_disp.astype(np.float64), region_costs, graph.edges, graph.edge_weights, lam_reg, tau_smooth_reg
        )
        round_logs.append(
            {
                "round": r_idx + 1,
                "energy_start": round(e_round_start, 4),
                "energy_end": round(e_round_end, 4),
                "energy_reduction": round(e_round_start - e_round_end, 4),
                "total_flips": sum(tr["flips"] for tr in tile_records),
                "tiles_improved": sum(1 for tr in tile_records if tr["accepted"]),
                "tiles": tile_records,
            }
        )

    # 4. Assemble Full-Image Raw Region Disparity Map + Crisp CUDA Narrow-Band Subpixel Refinement
    # Passing raw_region_disp directly (without blurry large-radius filtering) keeps foreground/background
    # object silhouettes razor sharp while the narrow +-4px CUDA band resolves smooth slanted surfaces.
    t_post0 = time.perf_counter()
    raw_region_disp = curr_disp[graph.labels].astype(np.float32)

    refined_disp, gpu_ref_ms = guided_refine_disparity_cuda(
        cost_vol=cost_vol,
        left_bgr=left_bgr,
        region_disp=raw_region_disp,
        half_band=max(guided_half_band, 4),
        prior_weight=guided_prior_weight,
    )
    t_post_ms = (time.perf_counter() - t_post0) * 1000.0
    t_total_ms = (time.perf_counter() - t_total0) * 1000.0

    e_final, m_final, s_final = compute_region_mrf_energy(
        curr_disp.astype(np.float64), region_costs, graph.edges, graph.edge_weights, lam_reg, tau_smooth_reg
    )

    label = method_label or f"Hybrid_CUDA_{solver_mode}"
    return HybridStereoResult(
        method=label,
        scene_id=scene_id,
        raw_region_disparity=raw_region_disp,
        refined_disparity=refined_disp,
        region_disparities=curr_disp,
        region_energy_init=round(e_init, 4),
        region_energy_final=round(e_final, 4),
        region_matching_final=round(m_final, 4),
        region_smoothness_final=round(s_final, 4),
        total_regions=graph.num_regions,
        regions_optimized_by_solver=len(visited_regions),
        tiles_count=len(tiles),
        fusion_rounds=fusion_rounds,
        timings_ms={
            "preprocess_ms": round(t_pre_ms, 3),
            "cost_ms": round(gpu_cost_ms, 3),
            "angle_opt_ms": round(total_angle_opt_ms, 3),
            "optimization_ms": round(total_opt_ms, 3),
            "communication_ms": round(total_comm_ms, 3),
            "postprocess_ms": round(t_post_ms, 3),
            "gpu_refine_ms": round(gpu_ref_ms, 3),
            "total_ms": round(t_total_ms, 3),
        },
        round_logs=round_logs,
        hardware_jobs=hardware_jobs,
        extra={
            "grid_shape": [grid_rows, grid_cols],
            "tile_shape": [tile_rows, tile_cols],
            "guided_half_band": guided_half_band,
            "qaoa_reps": qaoa_reps,
            "shots": shots,
            "full_image_coverage_pct": round(100.0 * len(visited_regions) / graph.num_regions, 2),
        },
    )
