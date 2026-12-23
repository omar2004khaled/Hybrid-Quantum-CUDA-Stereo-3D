"""Phase 3-4 Upgraded v2 Higher-Resolution Hierarchical Quantum Stereo Optimization.

Implements:
  - Dual-view Left-Right Consistency (LRC) pixel & region confidence weighting (purely local cost volume; NO SGM!)
  - Confidence-weighted discontinuity-preserving stereo MRF energy:
        E(D) = sum_r u_r * C_r(D_r) + lambda * sum_{(r,s)} w_rs * rho(D_r - D_s)
  - Hierarchical coarse-to-fine superpixel decomposition (e.g. 221 coarse -> 775..1044 fine variables)
  - Multi-scale overlapping tile QUBO builders supporting arbitrary tile widths (25q, 36q, 49q, 64q)
  - Edge-aware local slanted-plane surface recovery + narrow-band CUDA subpixel refinement
    (applied identically across Classical SA, Ideal QAOA, Noisy QAOA, and Real IBM QPU).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from stereo_qaoa.pipeline.cuda_backend import (
    aggregate_region_costs_cuda,
    compute_cost_volume_cuda,
    guided_refine_disparity_cuda,
)
from stereo_qaoa.quantum.exact_and_classical_qubo import solve_qubo_icm, solve_qubo_sa
from stereo_qaoa.quantum.qaoa_solver import (
    QAOARunResult,
    build_heron_like_noise_model,
    run_qaoa_aer,
)
from stereo_qaoa.quantum.qubo import (
    LatticeRegionGraph,
    OverlappingTile,
    QUBOProblem,
    build_lattice_superpixels,
    build_overlapping_tiles,
    extract_candidate_modes,
)


def compute_local_lrc_weights(
    cost_L: np.ndarray,
    cost_R: np.ndarray,
    lrc_thresh: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute purely local Winner-Takes-All Left-Right Consistency mask & uniqueness confidence.

    Uses ONLY the raw aggregated local cost volumes cost_L and cost_R (never SGM).
    Returns (lrc_valid_mask float32 in {0,1}, local_wta_disp int32).
    """
    H, W, D = cost_L.shape
    d_L = np.argmin(cost_L, axis=2).astype(np.int32)
    d_R = np.argmin(cost_R, axis=2).astype(np.int32)

    yy = np.broadcast_to(np.arange(H, dtype=np.int32)[:, None], (H, W))
    xx = np.broadcast_to(np.arange(W, dtype=np.int32)[None, :], (H, W))
    xr = xx - d_L
    inb = (xr >= 0) & (xr < W) & (d_L > 0)
    xr_safe = np.clip(xr, 0, W - 1)
    d_R_match = d_R[yy, xr_safe]
    lrc_ok = inb & (np.abs(d_L - d_R_match) <= lrc_thresh)
    return lrc_ok.astype(np.float32), d_L


def aggregate_lrc_weighted_region_costs(
    cost_L: np.ndarray,
    graph: LatticeRegionGraph,
    lrc_mask: Optional[np.ndarray] = None,
    occ_pixel_weight: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Aggregate per-region cost profiles weighting LRC-consistent in-bounds pixels cleanly.

    Also returns per-region unary reliability weights u_r in [0.15, 1.0].
    When lrc_mask is None, falls back to GPU unweighted region aggregation with u_r = 1.0.
    """
    t0 = time.perf_counter()
    H, W, D = cost_L.shape
    N = graph.num_regions

    if lrc_mask is None:
        reg_costs, _, gpu_ms = aggregate_region_costs_cuda(cost_L, graph.labels, N)
        u_weights = np.ones(N, dtype=np.float32)
    else:
        # Weight consistent pixels by 1.0 and inconsistent/occluded pixels by occ_pixel_weight
        pix_w = np.where(lrc_mask > 0.5, 1.0, occ_pixel_weight).astype(np.float32)
        weighted_vol = cost_L * pix_w[:, :, None]
        reg_num, _, gpu_ms = aggregate_region_costs_cuda(weighted_vol, graph.labels, N)
        flat_lbl = graph.labels.ravel()
        w_sum = np.bincount(flat_lbl, weights=pix_w.ravel(), minlength=N).astype(np.float32)
        # Convert from mean over region_counts back to weighted mean over pix_w
        reg_costs = (reg_num * graph.region_counts[:, None].astype(np.float32)) / np.maximum(w_sum[:, None], 1e-6)
        lrc_frac = np.bincount(flat_lbl, weights=lrc_mask.ravel(), minlength=N).astype(np.float32) / np.maximum(
            graph.region_counts.astype(np.float32), 1.0
        )
        u_weights = np.clip(0.15 + 0.85 * lrc_frac, 0.15, 1.0).astype(np.float32)

    # Neutralize left-border out-of-bounds occlusion bias (x < d) cleanly
    xx_grid = np.broadcast_to(np.arange(W, dtype=np.int32)[None, :], (H, W))
    flat_lbl = graph.labels.ravel()
    region_min_x = np.full(N, W, dtype=np.int32)
    np.minimum.at(region_min_x, flat_lbl, xx_grid.ravel())
    d_arr = np.arange(D, dtype=np.int32)

    for r in range(N):
        if region_min_x[r] < D:
            ys, xs = np.nonzero(graph.labels == r)
            r_cost = cost_L[ys, xs, :]
            n_pix = len(xs)
            inb = xs[:, None] >= d_arr[None, :]
            if lrc_mask is not None:
                pw = np.where(lrc_mask[ys, xs] > 0.5, 1.0, occ_pixel_weight).astype(np.float32)
                w_inb = np.where(inb, pw[:, None], 0.0)
                w_cnt = w_inb.sum(axis=0)
                inb_cnt = inb.sum(axis=0)
                good_d = (inb_cnt >= max(1, int(0.20 * n_pix))) & (w_cnt > 1e-6)
                if good_d.any():
                    sum_inb = (w_inb * r_cost).sum(axis=0)
                    reg_costs[r, good_d] = (sum_inb[good_d] / w_cnt[good_d]).astype(np.float32)
                    neutral = float(np.min(reg_costs[r, good_d])) + 0.015
                    reg_costs[r, ~good_d] = neutral
            else:
                inb_cnt = inb.sum(axis=0)
                good_d = inb_cnt >= max(1, int(0.20 * n_pix))
                if good_d.any():
                    sum_inb = np.where(inb, r_cost, 0.0).sum(axis=0)
                    reg_costs[r, good_d] = (sum_inb[good_d] / inb_cnt[good_d]).astype(np.float32)
                    neutral = float(np.min(reg_costs[r, good_d])) + 0.015
                    reg_costs[r, ~good_d] = neutral

    # Also down-weight regions fully inside the left border occlusion zone so smoothness propagates in cleanly
    if lrc_mask is not None:
        mean_x = np.bincount(flat_lbl, weights=xx_grid.ravel(), minlength=N) / np.maximum(graph.region_counts, 1)
        u_weights = np.where(mean_x < 0.08 * W, np.minimum(u_weights, 0.35), u_weights).astype(np.float32)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return reg_costs.astype(np.float32), u_weights, max(gpu_ms, elapsed_ms)


def compute_weighted_region_mrf_energy(
    region_disparities: np.ndarray,
    region_costs: np.ndarray,
    u_weights: np.ndarray,
    graph: LatticeRegionGraph,
    lam_reg: float = 0.055,
    tau_smooth: float = 10.0,
    penalty_type: str = "truncated_linear",
) -> tuple[float, float, float]:
    """Evaluate exact confidence-weighted region MRF energy:
        E(D) = sum_r u_r * C_r(D_r) + lam_reg * sum_{(r,s)} w_rs * rho(D_r - D_s)
    """
    N, D = region_costs.shape
    d_idx = np.clip(np.rint(region_disparities).astype(np.int64), 0, D - 1)
    matching = float(np.sum(u_weights * region_costs[np.arange(N), d_idx]))

    if len(graph.edges) == 0:
        return matching, matching, 0.0

    u = graph.edges[:, 0]
    v = graph.edges[:, 1]
    adiff = np.abs(region_disparities[u] - region_disparities[v])
    if penalty_type == "huber_truncated":
        delta = 2.0
        rho = np.where(adiff <= delta, 0.5 * (adiff ** 2) / delta, adiff - 0.5 * delta)
        rho = np.minimum(rho, tau_smooth)
    else:
        rho = np.minimum(adiff, tau_smooth)
    smoothness = float(lam_reg * np.sum(graph.edge_weights * rho))
    return matching + smoothness, matching, smoothness


def build_weighted_fusion_tile_qubo(
    tile_nodes: np.ndarray,
    cand0: np.ndarray,
    cand1: np.ndarray,
    curr_global_disp: np.ndarray,
    region_costs: np.ndarray,
    u_weights: np.ndarray,
    graph: LatticeRegionGraph,
    lam_reg: float = 0.055,
    tau_smooth: float = 10.0,
    penalty_type: str = "truncated_linear",
) -> QUBOProblem:
    """Construct exact 1-qubit-per-region confidence-weighted Fusion-Move QUBO for an overlapping tile."""
    n = len(tile_nodes)
    local_idx = {int(g): i for i, g in enumerate(tile_nodes)}
    linear = np.zeros(n, dtype=np.float64)
    quad: dict[tuple[int, int], float] = {}
    const = 0.0

    for i, g in enumerate(tile_nodes):
        g_i = int(g)
        ur = float(u_weights[g_i])
        c0 = ur * float(region_costs[g_i, int(cand0[g_i])])
        c1 = ur * float(region_costs[g_i, int(cand1[g_i])])
        const += c0
        linear[i] += (c1 - c0)

    def _rho(da: float, db: float) -> float:
        ad = abs(da - db)
        if penalty_type == "huber_truncated":
            delta = 2.0
            val = (0.5 * ad * ad / delta) if ad <= delta else (ad - 0.5 * delta)
            return min(val, tau_smooth)
        return min(ad, tau_smooth)

    for (u_g, v_g), w in zip(graph.edges, graph.edge_weights):
        u_g, v_g, w_f = int(u_g), int(v_g), float(w)
        u_in = u_g in local_idx
        v_in = v_g in local_idx

        if u_in and v_in:
            i, j = local_idx[u_g], local_idx[v_g]
            if i > j:
                i, j = j, i
                u_g, v_g = v_g, u_g
            e00 = lam_reg * w_f * _rho(float(cand0[u_g]), float(cand0[v_g]))
            e10 = lam_reg * w_f * _rho(float(cand1[u_g]), float(cand0[v_g]))
            e01 = lam_reg * w_f * _rho(float(cand0[u_g]), float(cand1[v_g]))
            e11 = lam_reg * w_f * _rho(float(cand1[u_g]), float(cand1[v_g]))
            const += e00
            linear[i] += (e10 - e00)
            linear[j] += (e01 - e00)
            q_ij = e11 - e10 - e01 + e00
            if abs(q_ij) > 1e-12:
                quad[(i, j)] = quad.get((i, j), 0.0) + q_ij
        elif u_in and not v_in:
            i = local_idx[u_g]
            dv = float(curr_global_disp[v_g])
            e0 = lam_reg * w_f * _rho(float(cand0[u_g]), dv)
            e1 = lam_reg * w_f * _rho(float(cand1[u_g]), dv)
            const += e0
            linear[i] += (e1 - e0)
        elif v_in and not u_in:
            j = local_idx[v_g]
            du = float(curr_global_disp[u_g])
            e0 = lam_reg * w_f * _rho(du, float(cand0[v_g]))
            e1 = lam_reg * w_f * _rho(du, float(cand1[v_g]))
            const += e0
            linear[j] += (e1 - e0)

    return QUBOProblem(
        n_vars=n,
        linear=linear,
        quad=quad,
        const=const,
        metadata={
            "encoding": "confidence_weighted_fusion_move",
            "tile_nodes": tile_nodes.tolist(),
            "cand0": [int(cand0[int(g)]) for g in tile_nodes],
            "cand1": [int(cand1[int(g)]) for g in tile_nodes],
            "non_submodular_edges": sum(1 for q in quad.values() if q < -1e-9),
            "total_quad_edges": len(quad),
        },
    )


def build_confidence_neighbor_proposal(
    curr_disp: np.ndarray,
    u_weights: np.ndarray,
    graph: LatticeRegionGraph,
    n_steps: int = 4,
) -> np.ndarray:
    """Propagate high-confidence disparities along color-similar edges into occluded/low-confidence regions."""
    N = graph.num_regions
    adj: list[list[tuple[int, float]]] = [[] for _ in range(N)]
    for (u, v), w in zip(graph.edges, graph.edge_weights):
        adj[int(u)].append((int(v), float(w)))
        adj[int(v)].append((int(u), float(w)))

    state = curr_disp.astype(np.float64).copy()
    conf = u_weights.astype(np.float64).copy()

    for _ in range(n_steps):
        nxt = state.copy()
        nxt_c = conf.copy()
        for r in range(N):
            if not adj[r]:
                continue
            nbr_d = np.array([state[v] for v, _ in adj[r]], dtype=np.float64)
            # Weight neighbors by color similarity^1.5 * neighbor reliability confidence!
            nbr_w = np.array([
                (max(w, 1e-4) ** 1.5) * (0.2 + conf[v]) for v, w in adj[r]
            ], dtype=np.float64)
            order = np.argsort(nbr_d)
            cdf = np.cumsum(nbr_w[order])
            nxt[r] = nbr_d[order[np.searchsorted(cdf, 0.5 * cdf[-1])]]
            nxt_c[r] = max(conf[r], 0.8 * float(np.max([conf[v] for v, _ in adj[r]])))
        state = nxt
        conf = nxt_c
    return np.rint(state).astype(np.int32)


def project_coarse_to_fine(
    coarse_disp_regions: np.ndarray,
    coarse_graph: LatticeRegionGraph,
    fine_graph: LatticeRegionGraph,
) -> np.ndarray:
    """Project coarse QAOA disparity solution onto fine superpixels via weighted spatial average/median."""
    coarse_img = coarse_disp_regions[coarse_graph.labels].astype(np.float32)
    fine_N = fine_graph.num_regions
    flat_f = fine_graph.labels.ravel()
    sums = np.bincount(flat_f, weights=coarse_img.ravel(), minlength=fine_N)
    means = sums / np.maximum(fine_graph.region_counts, 1)
    return np.rint(means).astype(np.int32)


def fit_local_slanted_planes(
    region_disp: np.ndarray,
    graph: LatticeRegionGraph,
    num_disp: int,
    same_surface_disp_thresh: float = 4.5,
    min_color_weight: float = 0.22,
    max_plane_offset_px: float = 3.5,
) -> np.ndarray:
    """Recover continuous local slanted planes strictly anchored to each region's discrete disparity D_r*.

    Fits d(x, y) = D_r* + a_r*(x - cx_r) + b_r*(y - cy_r) using only same-surface neighbors
    (|D_s* - D_r*| <= same_surface_disp_thresh and w_rs >= min_color_weight).
    Applied identically to Classical SA, Ideal QAOA, Noisy QAOA, and Real IBM QPU.
    """
    H, W = graph.labels.shape
    N = graph.num_regions
    yy, xx = np.indices((H, W), dtype=np.float32)
    flat_lbl = graph.labels.ravel()
    cnts = np.maximum(graph.region_counts.astype(np.float32), 1.0)
    cx = np.bincount(flat_lbl, weights=xx.ravel(), minlength=N) / cnts
    cy = np.bincount(flat_lbl, weights=yy.ravel(), minlength=N) / cnts

    adj: list[list[tuple[int, float]]] = [[] for _ in range(N)]
    for (u, v), w in zip(graph.edges, graph.edge_weights):
        adj[int(u)].append((int(v), float(w)))
        adj[int(v)].append((int(u), float(w)))

    a_coef = np.zeros(N, dtype=np.float32)
    b_coef = np.zeros(N, dtype=np.float32)
    d_f = region_disp.astype(np.float64)

    for r in range(N):
        pts_dx = []
        pts_dy = []
        pts_dd = []
        pts_w = []
        for s, w in adj[r]:
            if w >= min_color_weight and abs(d_f[s] - d_f[r]) <= same_surface_disp_thresh:
                pts_dx.append(cx[s] - cx[r])
                pts_dy.append(cy[s] - cy[r])
                pts_dd.append(d_f[s] - d_f[r])
                pts_w.append(w)
        if len(pts_dx) >= 2:
            A = np.column_stack([pts_dx, pts_dy])
            W_diag = np.array(pts_w, dtype=np.float64)
            y_vec = np.array(pts_dd, dtype=np.float64)
            # Ridge-regularized weighted least squares for (a_r, b_r)
            AtW = A.T * W_diag
            M = AtW @ A + np.eye(2) * 1e-2
            rhs = AtW @ y_vec
            try:
                ab = np.linalg.solve(M, rhs)
                a_coef[r] = float(np.clip(ab[0], -0.25, 0.25))
                b_coef[r] = float(np.clip(ab[1], -0.25, 0.25))
            except np.linalg.LinAlgError:
                pass

    base = region_disp[graph.labels].astype(np.float32)
    offset = a_coef[graph.labels] * (xx - cx[graph.labels]) + b_coef[graph.labels] * (yy - cy[graph.labels])
    offset = np.clip(offset, -max_plane_offset_px, max_plane_offset_px)
    return np.clip(base + offset, 0.0, float(num_disp - 1)).astype(np.float32)


@dataclass
class ScaleSpec:
    name: str
    grid_rows: int
    grid_cols: int
    tile_rows: int
    tile_cols: int
    stride_r: int
    stride_c: int
    rounds: int
    lam_reg: float = 0.055
    tau_smooth: float = 10.0
    compactness: float = 14.0


@dataclass
class HierarchicalQuantumResult:
    method: str
    scene_id: str
    raw_disparity: np.ndarray            # Pure discrete fine-scale superpixel disparity (pre-plane-fit & pre-CUDA-refine)
    plane_disparity: np.ndarray          # After local slanted-plane fit (pre-CUDA-refine)
    refined_disparity: np.ndarray        # Final disparity after +-3px CUDA subpixel narrow-band refinement
    fine_region_disparities: np.ndarray
    fine_energy_init: float
    fine_energy_final: float
    fine_matching_final: float
    fine_smoothness_final: float
    total_pixels: int
    coarse_regions_total: int
    coarse_regions_optimized: int
    fine_regions_total: int
    fine_regions_optimized: int
    total_circuits_executed: int
    timings_ms: dict[str, float]
    scale_logs: list[dict] = field(default_factory=list)
    hardware_jobs: list[dict] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


BatchSolverV2 = Callable[
    [list[tuple[OverlappingTile, QUBOProblem]], str, int, int],
    tuple[list[tuple[np.ndarray, float, dict]], dict],
]


def _make_sa_solver_v2(seed: int) -> BatchSolverV2:
    def _solve(batch, scale_name: str, round_idx: int, color_idx: int):
        t0 = time.perf_counter()
        out = []
        for tile, qubo in batch:
            sol = solve_qubo_sa(qubo, num_reads=20, num_sweeps=180, seed=seed + round_idx * 1000 + tile.tile_id)
            out.append((sol.best_x, sol.best_energy, {"runtime_ms": sol.runtime_ms}))
        return out, {"batch_exec_ms": (time.perf_counter() - t0) * 1000.0, "comm_ms": 0.0, "angle_opt_ms": 0.0}
    return _solve


def _make_aer_solver_v2(
    noisy: bool,
    reps: int,
    shots: int,
    seed: int,
    mps_bond_dim: int = 16,
    noise_model=None,
) -> BatchSolverV2:
    nm = noise_model if (noisy and noise_model is not None) else (build_heron_like_noise_model() if noisy else None)

    def _solve(batch, scale_name: str, round_idx: int, color_idx: int):
        out = []
        exec_ms = 0.0
        opt_ms = 0.0
        for tile, qubo in batch:
            res: QAOARunResult = run_qaoa_aer(
                qubo=qubo, reps=reps, shots=shots, noisy=noisy,
                noise_model=nm, seed=seed + round_idx * 1000 + tile.tile_id, mps_bond_dim=mps_bond_dim,
            )
            exec_ms += res.exec_ms
            opt_ms += res.angle_opt_ms
            out.append((
                res.best_x,
                res.best_energy,
                {
                    "mean_energy": res.mean_energy,
                    "analytical_expected_energy": res.analytical_expected_energy,
                    "circuit_depth": res.circuit_depth,
                    "two_qubit_gates": res.two_qubit_gates,
                    "feasible_shot_pct": res.feasible_shot_pct,
                },
            ))
        return out, {"batch_exec_ms": exec_ms, "angle_opt_ms": opt_ms, "comm_ms": 0.0}
    return _solve


def run_v2_hierarchical_stereo(
    scene_id: str,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    num_disp: int,
    scales: list[ScaleSpec],
    solver_mode: str = "qaoa_ideal",
    use_lrc_confidence: bool = True,
    use_slanted_planes: bool = True,
    penalty_type: str = "truncated_linear",
    cost_L_precomputed: Optional[np.ndarray] = None,
    cost_R_precomputed: Optional[np.ndarray] = None,
    cost_gpu_ms_precomputed: float = 0.0,
    cost_params: Optional[dict] = None,
    qaoa_reps: int = 1,
    shots: int = 1024,
    guided_half_band: int = 3,
    guided_prior_weight: float = 0.008,
    sigma_color_reg: float = 25.0,
    seed: int = 42,
    mps_bond_dim: int = 16,
    custom_batch_solver: Optional[BatchSolverV2] = None,
    method_label: Optional[str] = None,
) -> HierarchicalQuantumResult:
    """Run multi-scale hierarchical (or fine single-scale) CUDA + QUBO/QAOA stereo optimization."""
    t_total0 = time.perf_counter()
    H, W = left_bgr.shape[:2]

    # 1. Dual-view CUDA cost volumes (Left & Right for purely local LRC confidence!)
    if cost_L_precomputed is not None and (not use_lrc_confidence or cost_R_precomputed is not None):
        cost_L = cost_L_precomputed
        cost_R = cost_R_precomputed
        gpu_cost_ms = float(cost_gpu_ms_precomputed)
    else:
        cp = cost_params or {}
        cost_L, cost_R, gpu_cost_ms, _ = compute_cost_volume_cuda(
            left_bgr, right_bgr, num_disp, compute_right=use_lrc_confidence, **cp
        )

    t_pre0 = time.perf_counter()
    lrc_mask = None
    if use_lrc_confidence and cost_R is not None:
        lrc_mask, _ = compute_local_lrc_weights(cost_L, cost_R, lrc_thresh=2.0)

    if custom_batch_solver is not None:
        batch_solver = custom_batch_solver
    elif solver_mode == "classical_sa":
        batch_solver = _make_sa_solver_v2(seed)
    elif solver_mode == "qaoa_ideal":
        batch_solver = _make_aer_solver_v2(False, qaoa_reps, shots, seed, mps_bond_dim=mps_bond_dim)
    elif solver_mode == "qaoa_noisy":
        batch_solver = _make_aer_solver_v2(True, qaoa_reps, shots, seed, mps_bond_dim=mps_bond_dim)
    else:
        raise ValueError(f"Unsupported solver_mode: {solver_mode!r}")

    t_pre_ms = (time.perf_counter() - t_pre0) * 1000.0

    prev_graph: Optional[LatticeRegionGraph] = None
    prev_disp: Optional[np.ndarray] = None
    scale_logs: list[dict] = []
    hardware_jobs: list[dict] = []
    total_opt_ms = 0.0
    total_comm_ms = 0.0
    total_angle_ms = 0.0
    total_circuits = 0
    coarse_total = 0
    coarse_opt = 0

    for s_idx, spec in enumerate(scales):
        ts0 = time.perf_counter()
        graph = build_lattice_superpixels(
            left_bgr,
            grid_rows=spec.grid_rows,
            grid_cols=spec.grid_cols,
            compactness=spec.compactness,
            sigma_color=sigma_color_reg,
        )
        reg_costs, u_weights, reg_ms = aggregate_lrc_weighted_region_costs(cost_L, graph, lrc_mask=lrc_mask)
        gpu_cost_ms += reg_ms
        cands = extract_candidate_modes(reg_costs, graph, top_k=4, min_sep=4)
        tiles = build_overlapping_tiles(
            spec.grid_rows, spec.grid_cols, spec.tile_rows, spec.tile_cols, spec.stride_r, spec.stride_c
        )
        t_pre_ms += (time.perf_counter() - ts0) * 1000.0 - reg_ms

        # Initialize disparities for this scale
        if prev_graph is not None and prev_disp is not None:
            # Fine scale receives coarse QAOA global solution as base state!
            coarse_proj = project_coarse_to_fine(prev_disp, prev_graph, graph)
            curr_disp = coarse_proj.copy()
        else:
            coarse_proj = None
            curr_disp = cands[:, 0].astype(np.int32).copy()

        e_scale_init, _, _ = compute_weighted_region_mrf_energy(
            curr_disp.astype(np.float64), reg_costs, u_weights, graph,
            spec.lam_reg, spec.tau_smooth, penalty_type=penalty_type,
        )

        # Group overlapping tiles into 4 conflict-free color batches
        color_groups: dict[int, list[OverlappingTile]] = {0: [], 1: [], 2: [], 3: []}
        for t in tiles:
            color_groups[t.color_batch].append(t)

        visited: set[int] = set()
        round_recs = []

        for r_idx in range(spec.rounds):
            if r_idx == 0 and coarse_proj is not None:
                # Fine Round 1: Coarse QAOA global context vs Fine local CUDA sharp detail!
                cand0 = curr_disp.copy()
                cand1 = cands[:, 0].astype(np.int32).copy()
            elif r_idx == 0:
                # Coarse Round 1: Primary CUDA mode vs secondary distinct mode / consensus
                cand0 = curr_disp.copy()
                cand1 = cands[:, 1].astype(np.int32).copy()
            elif r_idx == 1:
                # Round 2: Confidence-guided color-weighted neighbor consensus (fixes occlusions & textureless walls!)
                cand0 = curr_disp.copy()
                cand1 = build_confidence_neighbor_proposal(curr_disp, u_weights, graph, n_steps=4)
            else:
                # Round 3+: Secondary fine CUDA mode vs current (resolves remaining local ambiguities)
                cand0 = curr_disp.copy()
                cand1 = np.where(curr_disp != cands[:, 1], cands[:, 1], cands[:, 2]).astype(np.int32)

            e_r0, _, _ = compute_weighted_region_mrf_energy(
                curr_disp.astype(np.float64), reg_costs, u_weights, graph,
                spec.lam_reg, spec.tau_smooth, penalty_type=penalty_type,
            )
            flips_r = 0
            improved_r = 0

            for color_idx in range(4):
                btiles = color_groups[color_idx]
                if not btiles:
                    continue
                bqubos = [
                    (
                        t,
                        build_weighted_fusion_tile_qubo(
                            t.node_ids, cand0, cand1, curr_disp, reg_costs, u_weights,
                            graph, spec.lam_reg, spec.tau_smooth, penalty_type=penalty_type,
                        ),
                    )
                    for t in btiles
                ]
                sols, bmeta = batch_solver(bqubos, spec.name, r_idx, color_idx)
                total_circuits += len(bqubos)
                total_opt_ms += float(bmeta.get("batch_exec_ms", 0.0))
                total_comm_ms += float(bmeta.get("comm_ms", 0.0))
                total_angle_ms += float(bmeta.get("angle_opt_ms", 0.0))
                if "ibm_job" in bmeta:
                    hardware_jobs.append(bmeta["ibm_job"])

                for (tile, qubo), (best_x, best_e, _) in zip(bqubos, sols):
                    visited.update(tile.node_ids.tolist())
                    e_stay = qubo.evaluate(np.zeros(qubo.n_vars, dtype=np.uint8))
                    if best_e < e_stay - 1e-12:
                        improved_r += 1
                        for li, gr in enumerate(tile.node_ids):
                            if best_x[li] == 1:
                                curr_disp[int(gr)] = int(cand1[int(gr)])
                                flips_r += 1

            e_r1, _, _ = compute_weighted_region_mrf_energy(
                curr_disp.astype(np.float64), reg_costs, u_weights, graph,
                spec.lam_reg, spec.tau_smooth, penalty_type=penalty_type,
            )
            round_recs.append(
                {
                    "round": r_idx + 1,
                    "energy_start": round(e_r0, 4),
                    "energy_end": round(e_r1, 4),
                    "energy_reduction": round(e_r0 - e_r1, 4),
                    "flips": flips_r,
                    "tiles_improved": improved_r,
                }
            )

        e_scale_end, m_end, s_end = compute_weighted_region_mrf_energy(
            curr_disp.astype(np.float64), reg_costs, u_weights, graph,
            spec.lam_reg, spec.tau_smooth, penalty_type=penalty_type,
        )
        scale_logs.append(
            {
                "scale_name": spec.name,
                "grid": [spec.grid_rows, spec.grid_cols],
                "tile": [spec.tile_rows, spec.tile_cols],
                "num_regions": graph.num_regions,
                "regions_optimized": len(visited),
                "num_tiles": len(tiles),
                "rounds": spec.rounds,
                "energy_init": round(e_scale_init, 4),
                "energy_final": round(e_scale_end, 4),
                "matching_final": round(m_end, 4),
                "smoothness_final": round(s_end, 4),
                "round_details": round_recs,
            }
        )
        if s_idx == 0 and len(scales) > 1:
            coarse_total = graph.num_regions
            coarse_opt = len(visited)

        prev_graph = graph
        prev_disp = curr_disp

    assert prev_graph is not None and prev_disp is not None
    # 3. Consistent Surface Recovery (identical for SA, Ideal QAOA, Noisy QAOA, and Real IBM QPU!)
    t_post0 = time.perf_counter()
    raw_disp = prev_disp[prev_graph.labels].astype(np.float32)
    if use_slanted_planes:
        plane_disp = fit_local_slanted_planes(prev_disp, prev_graph, num_disp)
    else:
        plane_disp = raw_disp.copy()

    refined_disp, gpu_ref_ms = guided_refine_disparity_cuda(
        cost_vol=cost_L,
        left_bgr=left_bgr,
        region_disp=plane_disp,
        half_band=guided_half_band,
        prior_weight=guided_prior_weight,
    )
    t_post_ms = (time.perf_counter() - t_post0) * 1000.0
    t_total_ms = (time.perf_counter() - t_total0) * 1000.0

    last_log = scale_logs[-1]
    label = method_label or f"v2_Hybrid_{solver_mode}"
    return HierarchicalQuantumResult(
        method=label,
        scene_id=scene_id,
        raw_disparity=raw_disp,
        plane_disparity=plane_disp,
        refined_disparity=refined_disp,
        fine_region_disparities=prev_disp,
        fine_energy_init=last_log["energy_init"],
        fine_energy_final=last_log["energy_final"],
        fine_matching_final=last_log["matching_final"],
        fine_smoothness_final=last_log["smoothness_final"],
        total_pixels=H * W,
        coarse_regions_total=coarse_total,
        coarse_regions_optimized=coarse_opt,
        fine_regions_total=prev_graph.num_regions,
        fine_regions_optimized=last_log["regions_optimized"],
        total_circuits_executed=total_circuits,
        timings_ms={
            "preprocess_ms": round(t_pre_ms, 3),
            "cost_ms": round(gpu_cost_ms, 3),
            "angle_opt_ms": round(total_angle_ms, 3),
            "optimization_ms": round(total_opt_ms, 3),
            "communication_ms": round(total_comm_ms, 3),
            "postprocess_ms": round(t_post_ms, 3),
            "gpu_refine_ms": round(gpu_ref_ms, 3),
            "total_ms": round(t_total_ms, 3),
        },
        scale_logs=scale_logs,
        hardware_jobs=hardware_jobs,
        extra={
            "use_lrc_confidence": use_lrc_confidence,
            "use_slanted_planes": use_slanted_planes,
            "penalty_type": penalty_type,
            "qaoa_reps": qaoa_reps,
            "shots": shots,
            "guided_half_band": guided_half_band,
        },
    )
