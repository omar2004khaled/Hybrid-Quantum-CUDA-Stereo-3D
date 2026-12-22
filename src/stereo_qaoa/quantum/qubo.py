"""Superpixel lattice decomposition, overlapping tiles, and QUBO/Ising stereo formulations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class LatticeRegionGraph:
    """Edge-aligned R x C SLIC superpixel lattice covering 100% of image pixels."""

    grid_rows: int
    grid_cols: int
    labels: np.ndarray        # (H, W) int32 in [0, R*C - 1], id = r * grid_cols + c
    mean_bgr: np.ndarray      # (N, 3) float32
    region_counts: np.ndarray # (N,) int32
    edges: np.ndarray         # (M, 2) int32 4-neighbor planar lattice edges (u < v)
    edge_weights: np.ndarray  # (M,) float32 color-aware smoothness weights w_uv

    @property
    def num_regions(self) -> int:
        return self.grid_rows * self.grid_cols


@dataclass
class QUBOProblem:
    """QUBO objective E(x) = const + sum_i linear[i]*x_i + sum_{(i,j)} quad[(i,j)]*x_i*x_j."""

    n_vars: int
    linear: np.ndarray               # (n_vars,) float64
    quad: dict[tuple[int, int], float]  # (i, j) with i < j -> weight
    const: float
    metadata: dict

    def evaluate(self, x: np.ndarray) -> float:
        """Evaluate exact QUBO energy for a single binary vector x of shape (n_vars,)."""
        xf = np.asarray(x, dtype=np.float64)
        val = self.const + float(np.dot(self.linear, xf))
        for (i, j), w in self.quad.items():
            if xf[i] and xf[j]:
                val += w
        return val

    def evaluate_batch(self, X: np.ndarray) -> np.ndarray:
        """Evaluate exact QUBO energy for a batch X of shape (B, n_vars) in {0, 1}."""
        Xf = np.asarray(X, dtype=np.float64)
        vals = self.const + Xf @ self.linear
        if self.quad:
            edges = np.array(list(self.quad.keys()), dtype=np.int64)
            weights = np.array(list(self.quad.values()), dtype=np.float64)
            vals = vals + (Xf[:, edges[:, 0]] * Xf[:, edges[:, 1]]) @ weights
        return vals

    def to_ising(self) -> tuple[np.ndarray, dict[tuple[int, int], float], float]:
        """Exact QUBO -> Ising transformation x_i = (1 - z_i) / 2, z_i in {+1, -1}.

        Returns (h, J, offset) such that:
            E_QUBO(x) == offset + sum_i h[i] * z_i + sum_{(i,j)} J[(i,j)] * z_i * z_j
        """
        h = -0.5 * self.linear.copy()
        J: dict[tuple[int, int], float] = {}
        offset = float(self.const + 0.5 * np.sum(self.linear))
        for (i, j), q in self.quad.items():
            if abs(q) < 1e-12:
                continue
            h[i] -= 0.25 * q
            h[j] -= 0.25 * q
            J[(i, j)] = 0.25 * q
            offset += 0.25 * q
        return h, J, offset


@dataclass
class OverlappingTile:
    tile_id: int
    tile_row: int
    tile_col: int
    color_batch: int          # 0..3 conflict-free color class for parallel SamplerV2 batching
    node_ids: np.ndarray      # (tile_rows * tile_cols,) global region indices
    local_grid_shape: tuple[int, int]


def build_lattice_superpixels(
    left_bgr: np.ndarray,
    grid_rows: int = 13,
    grid_cols: int = 17,
    compactness: float = 18.0,
    n_iter: int = 8,
    sigma_color: float = 25.0,
) -> LatticeRegionGraph:
    """Build edge-aligned SLIC superpixels anchored to an exact R x C topological lattice.

    Every pixel in the image is assigned to one of R*C superpixels whose boundaries conform
    to color/object edges while maintaining a strict 4-neighbor planar lattice adjacency graph.
    """
    H, W = left_bgr.shape[:2]
    N = grid_rows * grid_cols
    lab = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)

    step_y = H / float(grid_rows)
    step_x = W / float(grid_cols)
    S = 0.5 * (step_y + step_x)
    inv_S2 = 1.0 / (S * S)
    inv_m2 = 1.0 / (compactness * compactness)

    # Seed centers on regular grid
    cy = (np.arange(grid_rows, dtype=np.float32) + 0.5) * step_y
    cx = (np.arange(grid_cols, dtype=np.float32) + 0.5) * step_x
    seed_y, seed_x = np.meshgrid(cy, cx, indexing="ij")
    centers_y = seed_y.ravel().copy()
    centers_x = seed_x.ravel().copy()
    yi0 = np.clip(np.rint(centers_y).astype(np.int32), 0, H - 1)
    xi0 = np.clip(np.rint(centers_x).astype(np.int32), 0, W - 1)
    centers_lab = lab[yi0, xi0].copy()

    # Precompute pixel coordinates
    yy, xx = np.indices((H, W), dtype=np.float32)
    labels = np.zeros((H, W), dtype=np.int32)

    # Initial grid assignment for fast vectorized neighborhood search
    gy = np.clip((yy / step_y).astype(np.int32), 0, grid_rows - 1)
    gx = np.clip((xx / step_x).astype(np.int32), 0, grid_cols - 1)

    for _ in range(n_iter):
        best_dist = np.full((H, W), np.inf, dtype=np.float32)
        best_lbl = labels.copy()
        # Each pixel only considers the 3x3 surrounding lattice seeds -> O(9 * H * W) vectorized!
        for dr in (-1, 0, 1):
            rr = np.clip(gy + dr, 0, grid_rows - 1)
            for dc in (-1, 0, 1):
                cc = np.clip(gx + dc, 0, grid_cols - 1)
                cid = rr * grid_cols + cc
                dl = lab - centers_lab[cid]
                d_lab2 = dl[:, :, 0] ** 2 + dl[:, :, 1] ** 2 + dl[:, :, 2] ** 2
                d_xy2 = (yy - centers_y[cid]) ** 2 + (xx - centers_x[cid]) ** 2
                dist = d_lab2 * inv_m2 + d_xy2 * inv_S2
                better = dist < best_dist
                best_dist = np.where(better, dist, best_dist)
                best_lbl = np.where(better, cid, best_lbl)
        labels = best_lbl

        # Recompute cluster centers
        flat_lbl = labels.ravel()
        counts = np.bincount(flat_lbl, minlength=N).astype(np.float32)
        nonzero = counts > 0
        centers_y[nonzero] = np.bincount(flat_lbl, weights=yy.ravel(), minlength=N)[nonzero] / counts[nonzero]
        centers_x[nonzero] = np.bincount(flat_lbl, weights=xx.ravel(), minlength=N)[nonzero] / counts[nonzero]
        for ch in range(3):
            centers_lab[nonzero, ch] = (
                np.bincount(flat_lbl, weights=lab[:, :, ch].ravel(), minlength=N)[nonzero] / counts[nonzero]
            )

    # Ensure no region is empty (pin seed pixel if any region vanished)
    flat_lbl = labels.ravel()
    counts_i = np.bincount(flat_lbl, minlength=N).astype(np.int32)
    for r in range(grid_rows):
        for c in range(grid_cols):
            idx = r * grid_cols + c
            if counts_i[idx] == 0:
                py = int(np.clip(round((r + 0.5) * step_y), 0, H - 1))
                px = int(np.clip(round((c + 0.5) * step_x), 0, W - 1))
                labels[py, px] = idx
    flat_lbl = labels.ravel()
    counts_i = np.bincount(flat_lbl, minlength=N).astype(np.int32)

    # Compute mean BGR per region
    bgr_f = left_bgr.astype(np.float32)
    mean_bgr = np.zeros((N, 3), dtype=np.float32)
    for ch in range(3):
        mean_bgr[:, ch] = np.bincount(flat_lbl, weights=bgr_f[:, :, ch].ravel(), minlength=N) / np.maximum(
            counts_i, 1
        )

    # Build strict 4-neighbor planar lattice edges with color-similarity weights
    edge_list = []
    weight_list = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            u = r * grid_cols + c
            if c + 1 < grid_cols:
                v = r * grid_cols + (c + 1)
                cdiff = float(np.linalg.norm(mean_bgr[u] - mean_bgr[v]))
                w = float(np.exp(-cdiff / sigma_color))
                edge_list.append((u, v))
                weight_list.append(w)
            if r + 1 < grid_rows:
                v = (r + 1) * grid_cols + c
                cdiff = float(np.linalg.norm(mean_bgr[u] - mean_bgr[v]))
                w = float(np.exp(-cdiff / sigma_color))
                edge_list.append((u, v))
                weight_list.append(w)

    return LatticeRegionGraph(
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        labels=labels.astype(np.int32),
        mean_bgr=mean_bgr,
        region_counts=counts_i,
        edges=np.array(edge_list, dtype=np.int32),
        edge_weights=np.array(weight_list, dtype=np.float32),
    )


def build_overlapping_tiles(
    grid_rows: int = 13,
    grid_cols: int = 17,
    tile_rows: int = 5,
    tile_cols: int = 5,
    stride_r: int = 4,
    stride_c: int = 4,
) -> list[OverlappingTile]:
    """Decompose the R x C superpixel lattice into overlapping tiles covering 100% of regions.

    Groups tiles into 4 non-overlapping color batches (tr % 2, tc % 2) so each batch can be
    executed in parallel inside a single IBM SamplerV2 job while overlapping boundaries communicate
    between batches.
    """
    r_starts = list(range(0, max(1, grid_rows - tile_rows + 1), stride_r))
    if r_starts[-1] + tile_rows < grid_rows:
        r_starts.append(grid_rows - tile_rows)
    c_starts = list(range(0, max(1, grid_cols - tile_cols + 1), stride_c))
    if c_starts[-1] + tile_cols < grid_cols:
        c_starts.append(grid_cols - tile_cols)

    tiles: list[OverlappingTile] = []
    tid = 0
    for tr, r0 in enumerate(r_starts):
        for tc, c0 in enumerate(c_starts):
            nodes = []
            for r in range(r0, r0 + tile_rows):
                for c in range(c0, c0 + tile_cols):
                    nodes.append(r * grid_cols + c)
            color_batch = (tr % 2) * 2 + (tc % 2)
            tiles.append(
                OverlappingTile(
                    tile_id=tid,
                    tile_row=tr,
                    tile_col=tc,
                    color_batch=color_batch,
                    node_ids=np.array(nodes, dtype=np.int32),
                    local_grid_shape=(tile_rows, tile_cols),
                )
            )
            tid += 1

    # Verify 100% region coverage
    covered = set()
    for t in tiles:
        covered.update(t.node_ids.tolist())
    assert len(covered) == grid_rows * grid_cols, "Tiles must cover 100% of lattice regions"
    return tiles


def extract_candidate_modes(
    region_costs: np.ndarray,
    graph: LatticeRegionGraph,
    top_k: int = 4,
    min_sep: int = 4,
) -> np.ndarray:
    """Extract top-K distinct disparity modes per region from CUDA-aggregated cost profiles.

    Uses non-maximum suppression along disparity with separation >= min_sep px, ensuring
    distinct foreground/background hypotheses. Unimodal regions receive color-weighted
    neighbor consensus proposals as alternative candidates.
    """
    N, D = region_costs.shape
    cands = np.zeros((N, top_k), dtype=np.int32)

    # First pass: primary mode + distinct local minima via greedy NMS
    for r in range(N):
        prof = region_costs[r].copy()
        # Exclude disparity 0 only if higher disparities exist and 0 is boundary artifact
        order = np.argsort(prof)
        chosen: list[int] = []
        for d in order:
            d_i = int(d)
            if all(abs(d_i - prev) >= min_sep for prev in chosen):
                chosen.append(d_i)
                if len(chosen) == top_k:
                    break
        while len(chosen) < top_k:
            chosen.append(chosen[-1])
        cands[r] = chosen

    # Build neighbor adjacency for spatial proposal enrichment
    adj: list[list[tuple[int, float]]] = [[] for _ in range(N)]
    for (u, v), w in zip(graph.edges, graph.edge_weights):
        adj[int(u)].append((int(v), float(w)))
        adj[int(v)].append((int(u), float(w)))

    # If candidate 1 has significantly worse cost than candidate 0, replace with color-weighted
    # neighbor consensus when that consensus differs meaningfully from candidate 0
    primary = cands[:, 0].copy()
    for r in range(N):
        if not adj[r]:
            continue
        nbr_d = np.array([primary[v] for v, _ in adj[r]], dtype=np.float64)
        nbr_w = np.array([w for _, w in adj[r]], dtype=np.float64)
        # Weighted median / consensus
        order = np.argsort(nbr_d)
        cdf = np.cumsum(nbr_w[order])
        cons_d = int(round(nbr_d[order[np.searchsorted(cdf, 0.5 * cdf[-1])]]))
        if abs(cons_d - primary[r]) >= 2:
            # Make candidate 1 the spatial consensus if it has lower or competitive cost vs raw 2nd mode
            c_cons = region_costs[r, cons_d]
            c_m2 = region_costs[r, cands[r, 1]]
            if c_cons <= c_m2 + 0.08:
                cands[r, 1] = cons_d

    return cands


def build_neighbor_consensus_proposal(
    curr_disp: np.ndarray,
    graph: LatticeRegionGraph,
    n_steps: int = 3,
) -> np.ndarray:
    """Compute multi-hop color-weighted neighbor consensus disparity proposal for Round-2 Fusion Move.

    Diffuses disparity labels strictly along color-similar superpixel edges so occluded border strips
    and textureless walls receive spatially coherent proposals while sharp color edges are preserved.
    """
    N = graph.num_regions
    adj: list[list[tuple[int, float]]] = [[] for _ in range(N)]
    for (u, v), w in zip(graph.edges, graph.edge_weights):
        adj[int(u)].append((int(v), float(w)))
        adj[int(v)].append((int(u), float(w)))

    state = curr_disp.astype(np.float64).copy()
    for _ in range(n_steps):
        nxt = state.copy()
        for r in range(N):
            if not adj[r]:
                continue
            nbr_d = np.array([state[v] for v, _ in adj[r]], dtype=np.float64)
            nbr_w = np.array([w for _, w in adj[r]], dtype=np.float64)
            # Emphasize strong color-matched neighbors
            nbr_w = np.power(np.maximum(nbr_w, 1e-4), 1.5)
            order = np.argsort(nbr_d)
            cdf = np.cumsum(nbr_w[order])
            nxt[r] = nbr_d[order[np.searchsorted(cdf, 0.5 * cdf[-1])]]
        state = nxt
    return np.rint(state).astype(np.int32)


def build_fusion_move_tile_qubo(
    tile_nodes: np.ndarray,
    cand0: np.ndarray,
    cand1: np.ndarray,
    curr_global_disp: np.ndarray,
    region_costs: np.ndarray,
    graph: LatticeRegionGraph,
    lam_reg: float = 0.045,
    tau_smooth: float = 10.0,
) -> QUBOProblem:
    """Construct the EXACT 1-qubit-per-region Fusion-Move QUBO for an overlapping tile.

    Includes:
      - Exact unary matching cost C_r(d_r(x_r)) for all nodes in tile
      - Exact pairwise truncated smoothness lam_reg * w_rs * min(|d_r(x_r) - d_s(x_s)|, tau)
        for all internal tile edges (r, s)
      - Exact boundary coupling fields from exterior neighbors v not in tile (fixed at curr_global_disp[v])
    """
    n = len(tile_nodes)
    local_idx = {int(g): i for i, g in enumerate(tile_nodes)}
    linear = np.zeros(n, dtype=np.float64)
    quad: dict[tuple[int, int], float] = {}
    const = 0.0

    # Unary matching costs
    for i, g in enumerate(tile_nodes):
        g_i = int(g)
        c0 = float(region_costs[g_i, int(cand0[g_i])])
        c1 = float(region_costs[g_i, int(cand1[g_i])])
        const += c0
        linear[i] += (c1 - c0)

    def _V(da: float, db: float) -> float:
        return min(abs(da - db), tau_smooth)

    # Internal & boundary pairwise edges
    for (u_g, v_g), w in zip(graph.edges, graph.edge_weights):
        u_g, v_g, w_f = int(u_g), int(v_g), float(w)
        u_in = u_g in local_idx
        v_in = v_g in local_idx

        if u_in and v_in:
            i, j = local_idx[u_g], local_idx[v_g]
            if i > j:
                i, j = j, i
                u_g, v_g = v_g, u_g
            e00 = lam_reg * w_f * _V(float(cand0[u_g]), float(cand0[v_g]))
            e10 = lam_reg * w_f * _V(float(cand1[u_g]), float(cand0[v_g]))
            e01 = lam_reg * w_f * _V(float(cand0[u_g]), float(cand1[v_g]))
            e11 = lam_reg * w_f * _V(float(cand1[u_g]), float(cand1[v_g]))
            const += e00
            linear[i] += (e10 - e00)
            linear[j] += (e01 - e00)
            q_ij = e11 - e10 - e01 + e00
            if abs(q_ij) > 1e-12:
                quad[(i, j)] = quad.get((i, j), 0.0) + q_ij
        elif u_in and not v_in:
            # Boundary coupling from exterior neighbor v_g
            i = local_idx[u_g]
            dv = float(curr_global_disp[v_g])
            e0 = lam_reg * w_f * _V(float(cand0[u_g]), dv)
            e1 = lam_reg * w_f * _V(float(cand1[u_g]), dv)
            const += e0
            linear[i] += (e1 - e0)
        elif v_in and not u_in:
            j = local_idx[v_g]
            du = float(curr_global_disp[u_g])
            e0 = lam_reg * w_f * _V(du, float(cand0[v_g]))
            e1 = lam_reg * w_f * _V(du, float(cand1[v_g]))
            const += e0
            linear[j] += (e1 - e0)

    return QUBOProblem(
        n_vars=n,
        linear=linear,
        quad=quad,
        const=const,
        metadata={
            "encoding": "fusion_move_binary",
            "tile_nodes": tile_nodes.tolist(),
            "cand0": [int(cand0[int(g)]) for g in tile_nodes],
            "cand1": [int(cand1[int(g)]) for g in tile_nodes],
            "non_submodular_edges": sum(1 for q in quad.values() if q < -1e-9),
            "total_quad_edges": len(quad),
        },
    )


def build_onehot_tile_qubo(
    tile_nodes: np.ndarray,
    candidates: np.ndarray,   # (N_total, K)
    region_costs: np.ndarray,
    graph: LatticeRegionGraph,
    lam_reg: float = 0.045,
    tau_smooth: float = 10.0,
    penalty: Optional[float] = None,
) -> QUBOProblem:
    """One-hot QUBO formulation (K qubits/region) for encoding trade-off benchmarking."""
    n_reg = len(tile_nodes)
    K = candidates.shape[1]
    n_vars = n_reg * K
    local_idx = {int(g): i for i, g in enumerate(tile_nodes)}

    # Automatic penalty guaranteed to exceed max single-region cost+smoothness gain
    if penalty is None:
        penalty = float(2.0 * (1.0 + 4.0 * lam_reg * tau_smooth))

    linear = np.zeros(n_vars, dtype=np.float64)
    quad: dict[tuple[int, int], float] = {}
    const = float(n_reg * penalty)  # from P * sum_r (sum_k x_{r,k} - 1)^2

    # Unary matching + one-hot constraint P*(sum x - 1)^2 = P - P*sum x + 2P*sum_{a<b} x_a x_b
    for i, g in enumerate(tile_nodes):
        g_i = int(g)
        for k in range(K):
            vid = i * K + k
            linear[vid] += float(region_costs[g_i, int(candidates[g_i, k])]) - penalty
        for a in range(K):
            for b in range(a + 1, K):
                pair = (i * K + a, i * K + b)
                quad[pair] = quad.get(pair, 0.0) + 2.0 * penalty

    # Pairwise smoothness across internal tile edges
    for (u_g, v_g), w in zip(graph.edges, graph.edge_weights):
        u_g, v_g, w_f = int(u_g), int(v_g), float(w)
        if u_g in local_idx and v_g in local_idx:
            i, j = local_idx[u_g], local_idx[v_g]
            for a in range(K):
                for b in range(K):
                    va, vb = i * K + a, j * K + b
                    if va > vb:
                        va, vb = vb, va
                    e = lam_reg * w_f * min(abs(float(candidates[u_g, a]) - float(candidates[v_g, b])), tau_smooth)
                    if abs(e) > 1e-12:
                        quad[(va, vb)] = quad.get((va, vb), 0.0) + e

    return QUBOProblem(
        n_vars=n_vars,
        linear=linear,
        quad=quad,
        const=const,
        metadata={
            "encoding": f"one_hot_K{K}",
            "n_regions": n_reg,
            "K": K,
            "penalty": penalty,
            "tile_nodes": tile_nodes.tolist(),
            "total_quad_edges": len(quad),
        },
    )


def decode_onehot_bitstring(x: np.ndarray, n_regions: int, K: int) -> tuple[np.ndarray, bool]:
    """Decode a one-hot bitstring into candidate indices in [0, K-1] and validity flag."""
    mat = np.asarray(x, dtype=np.int32).reshape(n_regions, K)
    row_sums = mat.sum(axis=1)
    is_feasible = bool(np.all(row_sums == 1))
    # Fallback projection for infeasible bitstrings: pick first 1 or 0
    indices = np.argmax(mat, axis=1).astype(np.int32)
    return indices, is_feasible
