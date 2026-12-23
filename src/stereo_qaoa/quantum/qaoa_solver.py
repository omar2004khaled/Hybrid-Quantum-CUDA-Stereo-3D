"""QAOA circuit construction, analytical p=1 angle optimization, Aer ideal/noisy simulation, and bitstring decoding."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from scipy.optimize import minimize

from stereo_qaoa.quantum.qubo import QUBOProblem, decode_onehot_bitstring


@dataclass
class QAOARunResult:
    solver: str
    best_x: np.ndarray            # (n_vars,) uint8
    best_energy: float
    mean_energy: float
    gammas: list[float]
    betas: list[float]
    analytical_expected_energy: float
    shots: int
    n_qubits: int
    circuit_depth: int
    two_qubit_gates: int
    feasible_shot_pct: float
    angle_opt_ms: float
    exec_ms: float
    decode_ms: float
    counts: dict[str, int]
    extra: dict


def exact_p1_ising_expectation(
    h: np.ndarray,
    J: dict[tuple[int, int], float],
    offset: float,
    gamma: float,
    beta: float,
) -> float:
    """Exact closed-form O(|E|) expectation <gamma, beta | H_C | gamma, beta> for p=1 QAOA.

    Follows Ozaeta, van Dam & McMahon (Quantum Sci. Technol. 2022) for arbitrary Ising graphs
    H_C = offset + sum_i h_i Z_i + sum_{(i,j)} J_{ij} Z_i Z_j with
    U_C(gamma) = exp(-i * gamma * H_C), U_B(beta) = exp(-i * beta * sum X_i).
    """
    n = len(h)
    adj: list[dict[int, float]] = [{} for _ in range(n)]
    for (u, v), j_uv in J.items():
        adj[u][v] = j_uv
        adj[v][u] = j_uv

    s2b = np.sin(2.0 * beta)
    c2b = np.cos(2.0 * beta)

    # Precompute cos(2*gamma*J_uv)
    cos_J: list[dict[int, float]] = [{} for _ in range(n)]
    for u in range(n):
        for v, j_uv in adj[u].items():
            cos_J[u][v] = float(np.cos(2.0 * gamma * j_uv))

    # Single-qubit <Z_u> = +sin(2b) * sin(2g*h_u) * prod_{k in N(u)} cos(2g*J_uk)
    exp_val = float(offset)
    for u in range(n):
        if abs(h[u]) < 1e-14:
            continue
        prod_u = 1.0
        for c_val in cos_J[u].values():
            prod_u *= c_val
        z_u = s2b * np.sin(2.0 * gamma * h[u]) * prod_u
        exp_val += h[u] * z_u

    # Two-qubit <Z_u Z_v> for every edge (u, v)
    for (u, v), j_uv in J.items():
        s2g_j = np.sin(2.0 * gamma * j_uv)
        # prod over N(u) \ {v} and N(v) \ {u}
        nu = adj[u]
        nv = adj[v]
        prod_u_ex = 1.0
        for k, c_val in cos_J[u].items():
            if k != v:
                prod_u_ex *= c_val
        prod_v_ex = 1.0
        for k, c_val in cos_J[v].items():
            if k != u:
                prod_v_ex *= c_val

        # Term 1: <Y_u Z_v + Z_u Y_v> contribution
        term_yz = s2b * c2b * s2g_j * (
            np.cos(2.0 * gamma * h[u]) * prod_u_ex + np.cos(2.0 * gamma * h[v]) * prod_v_ex
        )

        # Term 2: <Y_u Y_v> contribution (handles both triangle-free grids and general graphs!)
        common = [k for k in nu if k in nv]
        if not common:
            # Fast exact bipartite/triangle-free simplification
            term_yy = (s2b * s2b) * np.sin(2.0 * gamma * h[u]) * np.sin(2.0 * gamma * h[v]) * prod_u_ex * prod_v_ex
        else:
            sym_diff_prod = 1.0
            for k, c_val in cos_J[u].items():
                if k != v and k not in nv:
                    sym_diff_prod *= c_val
            for k, c_val in cos_J[v].items():
                if k != u and k not in nu:
                    sym_diff_prod *= c_val
            prod_minus = 1.0
            prod_plus = 1.0
            for k in common:
                prod_minus *= np.cos(2.0 * gamma * (nu[k] - nv[k]))
                prod_plus *= np.cos(2.0 * gamma * (nu[k] + nv[k]))
            term_yy = (
                0.5
                * (s2b * s2b)
                * sym_diff_prod
                * (
                    np.cos(2.0 * gamma * (h[u] - h[v])) * prod_minus
                    - np.cos(2.0 * gamma * (h[u] + h[v])) * prod_plus
                )
            )

        exp_val += j_uv * (term_yz + term_yy)

    return float(exp_val)


def optimize_p1_qaoa_angles(
    h: np.ndarray,
    J: dict[tuple[int, int], float],
    offset: float,
    grid_gamma: int = 19,
    grid_beta: int = 13,
) -> tuple[float, float, float, float]:
    """Find optimal p=1 QAOA angles (gamma*, beta*) using exact analytical landscape + Nelder-Mead polish.

    Returns (gamma_opt, beta_opt, expected_energy, opt_ms).
    """
    t0 = time.perf_counter()
    # Scale gamma search range inversely to characteristic Hamiltonian energy scale
    coeff_vals = list(np.abs(h)) + [abs(v) for v in J.values()]
    scale = float(np.median([c for c in coeff_vals if c > 1e-6])) if any(c > 1e-6 for c in coeff_vals) else 1.0
    g_max = min(np.pi / max(scale, 0.05), 6.0 * np.pi)

    gammas = np.linspace(-g_max, g_max, grid_gamma)
    betas = np.linspace(-np.pi / 4.0, np.pi / 4.0, grid_beta)

    best_e = np.inf
    best_pair = (0.5 / max(scale, 0.1), np.pi / 8.0)

    # Coarse grid sweep to avoid local minima
    for g in gammas:
        for b in betas:
            val = exact_p1_ising_expectation(h, J, offset, float(g), float(b))
            if val < best_e:
                best_e = val
                best_pair = (float(g), float(b))

    # Local continuous refinement from best grid point
    res = minimize(
        lambda x: exact_p1_ising_expectation(h, J, offset, float(x[0]), float(x[1])),
        x0=np.array(best_pair, dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 120},
    )
    if float(res.fun) < best_e:
        best_e = float(res.fun)
        best_pair = (float(res.x[0]), float(res.x[1]))

    ms = (time.perf_counter() - t0) * 1000.0
    return best_pair[0], best_pair[1], best_e, ms


def _edge_color_layers(edges: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Greedy edge coloring to pack commuting RZZ gates into minimum parallel depth layers."""
    layers: list[list[tuple[int, int]]] = []
    layer_used: list[set[int]] = []
    for u, v in edges:
        placed = False
        for lay, used in zip(layers, layer_used):
            if u not in used and v not in used:
                lay.append((u, v))
                used.add(u)
                used.add(v)
                placed = True
                break
        if not placed:
            layers.append([(u, v)])
            layer_used.append({u, v})
    return layers


def build_qaoa_circuit(
    h: np.ndarray,
    J: dict[tuple[int, int], float],
    gammas: list[float],
    betas: list[float],
    measure: bool = True,
) -> QuantumCircuit:
    """Build a depth-p QAOA QuantumCircuit with edge-colored parallel RZZ layers."""
    n = len(h)
    qc = QuantumCircuit(n)
    qc.h(range(n))

    active_edges = [(u, v) for (u, v), w in J.items() if abs(w) > 1e-12]
    layers = _edge_color_layers(active_edges)

    for g, b in zip(gammas, betas):
        # Single-qubit phase rotations: exp(-i * g * h_i * Z_i) = RZ(2 * g * h_i)
        for i in range(n):
            if abs(h[i]) > 1e-12:
                qc.rz(2.0 * float(g) * float(h[i]), i)
        # Two-qubit Ising couplings: exp(-i * g * J_ij * Z_i Z_j) = RZZ(2 * g * J_ij)
        for lay in layers:
            for u, v in lay:
                qc.rzz(2.0 * float(g) * float(J[(u, v)]), u, v)
        # Mixer layer: exp(-i * b * X_i) = RX(2 * b)
        for i in range(n):
            qc.rx(2.0 * float(b), i)

    if measure:
        qc.measure_all()
    return qc


def build_heron_like_noise_model(
    p1q: float = 3.0e-4,
    p2q: float = 3.5e-3,
    p_readout: float = 1.5e-2,
) -> NoiseModel:
    """Realistic IBM Heron-class depolarizing + readout noise model for local noisy validation."""
    nm = NoiseModel()
    err_1q = depolarizing_error(p1q, 1)
    err_2q = depolarizing_error(p2q, 2)
    ro = ReadoutError([[1.0 - p_readout, p_readout], [p_readout, 1.0 - p_readout]])
    nm.add_all_qubit_quantum_error(err_1q, ["rz", "sx", "x", "rx", "h"])
    nm.add_all_qubit_quantum_error(err_2q, ["cx", "cz", "rzz"])
    nm.add_all_qubit_readout_error(ro)
    return nm


def decode_counts_to_qubo(
    counts: dict[str, int],
    qubo: QUBOProblem,
) -> tuple[np.ndarray, float, float, float, float]:
    """Decode Qiskit measurement counts into best QUBO solution.

    NOTE: Qiskit bitstrings are little-endian ('q_{n-1} ... q_0'), so we reverse each string
    to map index i -> qubit i (variable x_i).

    Returns (best_x, best_energy, mean_energy, feasible_shot_pct, decode_ms).
    """
    t0 = time.perf_counter()
    n = qubo.n_vars
    is_onehot = str(qubo.metadata.get("encoding", "")).startswith("one_hot")
    K = int(qubo.metadata.get("K", 1))
    n_reg = int(qubo.metadata.get("n_regions", n))

    bitstrings = list(counts.keys())
    freqs = np.array([counts[b] for b in bitstrings], dtype=np.float64)
    total_shots = float(freqs.sum())

    # Clean spaces if multiple classical registers exist, reverse little-endian -> x[0..n-1]
    X = np.zeros((len(bitstrings), n), dtype=np.uint8)
    for idx, raw_bs in enumerate(bitstrings):
        clean = raw_bs.replace(" ", "")
        rev = clean[::-1]
        for q in range(min(n, len(rev))):
            if rev[q] == "1":
                X[idx, q] = 1

    energies = qubo.evaluate_batch(X)
    mean_energy = float(np.dot(energies, freqs) / max(total_shots, 1.0))

    if is_onehot:
        feasible_mask = np.zeros(len(bitstrings), dtype=bool)
        for idx in range(len(bitstrings)):
            _, ok = decode_onehot_bitstring(X[idx], n_reg, K)
            feasible_mask[idx] = ok
        feasible_pct = float(freqs[feasible_mask].sum() / max(total_shots, 1.0) * 100.0)
        if feasible_mask.any():
            feas_indices = np.flatnonzero(feasible_mask)
            best_pos = int(feas_indices[np.argmin(energies[feas_indices])])
        else:
            best_pos = int(np.argmin(energies))
    else:
        feasible_pct = 100.0
        best_pos = int(np.argmin(energies))

    best_x = X[best_pos].copy()
    best_energy = float(energies[best_pos])
    decode_ms = (time.perf_counter() - t0) * 1000.0
    return best_x, best_energy, mean_energy, feasible_pct, decode_ms


def run_qaoa_aer(
    qubo: QUBOProblem,
    reps: int = 1,
    shots: int = 1024,
    noisy: bool = False,
    noise_model: Optional[NoiseModel] = None,
    seed: int = 42,
    mps_bond_dim: int = 16,
) -> QAOARunResult:
    """Solve a QUBO instance with QAOA on Qiskit Aer (ideal or noisy simulator)."""
    h, J, offset = qubo.to_ising()
    n = qubo.n_vars

    # Analytical optimal p=1 angles (generalized via linear ramp interpolation if reps > 1)
    g1, b1, exp_e, opt_ms = optimize_p1_qaoa_angles(h, J, offset)
    if reps == 1:
        gammas = [g1]
        betas = [b1]
    else:
        # Standard linear annealing schedule around optimal p=1 scale
        gammas = [g1 * (k + 0.5) / reps for k in range(reps)]
        betas = [b1 * (1.0 - (k + 0.5) / reps) for k in range(reps)]

    qc = build_qaoa_circuit(h, J, gammas, betas, measure=True)

    # Choose simulation backend method: statevector for <=16 qubits, MPS for >16 qubits (fast for 25-qubit 2D grids)
    method = "matrix_product_state" if n > 16 else "automatic"
    sim_kwargs: dict = {
        "method": method,
        "seed_simulator": seed,
        "max_parallel_threads": 16,
    }
    if method == "matrix_product_state":
        sim_kwargs["matrix_product_state_max_bond_dimension"] = mps_bond_dim
        if noisy:
            sim_kwargs["max_parallel_shots"] = 16

    if noisy:
        nm = noise_model if noise_model is not None else build_heron_like_noise_model()
        sim = AerSimulator(noise_model=nm, **sim_kwargs)
        # Transpile to basis gates matching noise model (cz, rz, sx, x)
        tqc = transpile(qc, basis_gates=["rz", "sx", "x", "cz"], optimization_level=2, seed_transpiler=seed)
        solver_name = f"QAOA_NoisySim_p{reps}"
    else:
        sim = AerSimulator(**sim_kwargs)
        tqc = transpile(qc, basis_gates=["h", "rz", "rx", "rzz", "cx", "cz"], optimization_level=1, seed_transpiler=seed)
        solver_name = f"QAOA_IdealSim_p{reps}"

    t0 = time.perf_counter()
    job = sim.run(tqc, shots=shots, seed_simulator=seed)
    counts = job.result().get_counts()
    exec_ms = (time.perf_counter() - t0) * 1000.0

    best_x, best_e, mean_e, feas_pct, decode_ms = decode_counts_to_qubo(counts, qubo)
    ops = tqc.count_ops()
    n_2q = int(ops.get("cz", 0) + ops.get("cx", 0) + ops.get("rzz", 0))

    return QAOARunResult(
        solver=solver_name,
        best_x=best_x,
        best_energy=best_e,
        mean_energy=mean_e,
        gammas=gammas,
        betas=betas,
        analytical_expected_energy=exp_e,
        shots=shots,
        n_qubits=n,
        circuit_depth=int(tqc.depth()),
        two_qubit_gates=n_2q,
        feasible_shot_pct=feas_pct,
        angle_opt_ms=round(opt_ms, 3),
        exec_ms=round(exec_ms, 3),
        decode_ms=round(decode_ms, 3),
        counts=counts,
        extra={"sim_method": method, "noisy": noisy},
    )
