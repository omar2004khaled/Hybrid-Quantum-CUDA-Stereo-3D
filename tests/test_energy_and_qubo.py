"""Unit tests verifying QUBO exactness, Ising mapping, overlapping tile coverage, and classical solvers."""

import numpy as np
from stereo_qaoa.pipeline.energy import compute_region_mrf_energy
from stereo_qaoa.quantum.exact_and_classical_qubo import solve_qubo_exact, solve_qubo_icm, solve_qubo_sa
from stereo_qaoa.quantum.qubo import (
    build_fusion_move_tile_qubo,
    build_lattice_superpixels,
    build_onehot_tile_qubo,
    build_overlapping_tiles,
    decode_onehot_bitstring,
)


def test_qubo_to_ising_exact_equivalence() -> None:
    rng = np.random.default_rng(7)
    H, W = 60, 80
    img = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
    graph = build_lattice_superpixels(img, grid_rows=3, grid_cols=4)
    region_costs = rng.uniform(0.05, 0.9, size=(graph.num_regions, 20)).astype(np.float32)
    cand0 = rng.integers(2, 18, size=graph.num_regions, dtype=np.int32)
    cand1 = rng.integers(2, 18, size=graph.num_regions, dtype=np.int32)
    tile_nodes = np.arange(graph.num_regions, dtype=np.int32)

    qubo = build_fusion_move_tile_qubo(tile_nodes, cand0, cand1, cand0, region_costs, graph, lam_reg=0.1, tau_smooth=8.0)
    h, J, offset = qubo.to_ising()

    # Check exact agreement across random bitstrings between QUBO, Ising, and direct MRF energy!
    for _ in range(30):
        x = rng.integers(0, 2, size=qubo.n_vars, dtype=np.uint8)
        e_qubo = qubo.evaluate(x)
        z = 1.0 - 2.0 * x.astype(np.float64)
        e_ising = offset + float(np.dot(h, z)) + sum(w * z[i] * z[j] for (i, j), w in J.items())
        d_vec = np.where(x == 1, cand1, cand0).astype(np.float64)
        e_mrf, _, _ = compute_region_mrf_energy(d_vec, region_costs, graph.edges, graph.edge_weights, 0.1, 8.0)
        assert abs(e_qubo - e_ising) < 1e-10
        assert abs(e_qubo - e_mrf) < 1e-6


def test_overlapping_tiles_100_percent_coverage() -> None:
    tiles = build_overlapping_tiles(13, 17, 5, 5, 4, 4)
    assert len(tiles) == 12
    covered = set()
    by_color = {0: [], 1: [], 2: [], 3: []}
    for t in tiles:
        assert len(t.node_ids) == 25
        covered.update(t.node_ids.tolist())
        by_color[t.color_batch].append(set(t.node_ids.tolist()))
    assert len(covered) == 13 * 17
    # Verify tiles within the same color batch are strictly disjoint!
    for c, sets in by_color.items():
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                assert sets[i].isdisjoint(sets[j]), f"Overlap within color batch {c}!"


def test_exact_vs_sa_and_onehot_encoding() -> None:
    rng = np.random.default_rng(19)
    img = rng.integers(0, 256, size=(40, 40, 3), dtype=np.uint8)
    graph = build_lattice_superpixels(img, grid_rows=2, grid_cols=2)
    region_costs = rng.uniform(0.05, 0.9, size=(4, 16)).astype(np.float32)
    cands = rng.integers(1, 15, size=(4, 3), dtype=np.int32)
    nodes = np.arange(4, dtype=np.int32)

    # Fusion-move exact vs SA
    q_fm = build_fusion_move_tile_qubo(nodes, cands[:, 0], cands[:, 1], cands[:, 0], region_costs, graph)
    ex_fm = solve_qubo_exact(q_fm)
    sa_fm = solve_qubo_sa(q_fm, num_reads=16, num_sweeps=100)
    icm_fm = solve_qubo_icm(q_fm)
    assert abs(sa_fm.best_energy - ex_fm.best_energy) < 1e-9
    assert icm_fm.best_energy >= ex_fm.best_energy - 1e-9

    # One-hot (4 regions x 3 cands = 12 vars) exact optimum must be feasible!
    q_oh = build_onehot_tile_qubo(nodes, cands, region_costs, graph)
    ex_oh = solve_qubo_exact(q_oh)
    _, feas = decode_onehot_bitstring(ex_oh.best_x, 4, 3)
    assert feas is True
