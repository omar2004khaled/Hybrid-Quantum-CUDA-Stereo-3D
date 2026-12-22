"""Unit tests verifying analytical p=1 QAOA energy vs exact statevector, bit order, and ideal/noisy Aer."""

import numpy as np
from qiskit.quantum_info import Statevector

from stereo_qaoa.quantum.exact_and_classical_qubo import solve_qubo_exact
from stereo_qaoa.quantum.qaoa_solver import (
    build_qaoa_circuit,
    exact_p1_ising_expectation,
    optimize_p1_qaoa_angles,
    run_qaoa_aer,
)
from stereo_qaoa.quantum.qubo import QUBOProblem


def _make_sample_qubo(n: int = 6, with_triangle: bool = True) -> QUBOProblem:
    rng = np.random.default_rng(99)
    linear = rng.uniform(-1.0, 1.0, size=n)
    quad = {(i, i + 1): float(rng.uniform(-0.8, 0.8)) for i in range(n - 1)}
    if with_triangle and n >= 4:
        quad[(0, 2)] = 0.45
        quad[(1, 3)] = -0.35
    return QUBOProblem(n_vars=n, linear=linear, quad=quad, const=1.25, metadata={"encoding": "fusion_move_binary"})


def test_analytical_p1_matches_exact_statevector() -> None:
    """Verify exact_p1_ising_expectation agrees with exact quantum Statevector to < 1e-10 (including triangles!)."""
    qubo = _make_sample_qubo(n=6, with_triangle=True)
    h, J, offset = qubo.to_ising()
    gamma, beta = 0.43, -0.29

    e_analytic = exact_p1_ising_expectation(h, J, offset, gamma, beta)

    qc = build_qaoa_circuit(h, J, [gamma], [beta], measure=False)
    sv = Statevector.from_instruction(qc)
    probs = sv.probabilities_dict()

    # Exact expectation over all basis states using our bit-order convention (reversed Qiskit bitstring)
    e_sv = 0.0
    for bs, p in probs.items():
        x = np.array([1 if ch == "1" else 0 for ch in bs[::-1]], dtype=np.uint8)
        e_sv += p * qubo.evaluate(x)

    assert abs(e_analytic - e_sv) < 1e-10, f"Analytical {e_analytic} != Statevector {e_sv}"


def test_qaoa_ideal_and_noisy_beats_random_on_small_qubo() -> None:
    qubo = _make_sample_qubo(n=9, with_triangle=False)
    exact = solve_qubo_exact(qubo)

    res_ideal = run_qaoa_aer(qubo, reps=1, shots=1024, noisy=False, seed=42)
    res_noisy = run_qaoa_aer(qubo, reps=1, shots=1024, noisy=True, seed=42)

    assert res_ideal.feasible_shot_pct == 100.0
    assert res_ideal.best_energy >= exact.best_energy - 1e-9
    # QAOA expected energy must strictly beat uniform random guessing
    assert res_ideal.mean_energy < exact.extra["mean_random_energy"]
    # Best sampled bitstring on 9-qubit instance should hit exact or near-exact optimum
    assert res_ideal.best_energy <= exact.best_energy + 0.05
    assert res_noisy.best_energy <= exact.extra["mean_random_energy"]


def test_qaoa_25_qubit_planar_grid_mps_simulation() -> None:
    """Verify 5x5 = 25-qubit planar Fusion-Move tile runs smoothly via Aer MPS (ideal & noisy)."""
    rng = np.random.default_rng(11)
    n = 25
    linear = rng.uniform(-0.6, 0.6, size=n)
    quad = {}
    for r in range(5):
        for c in range(5):
            u = r * 5 + c
            if c + 1 < 5:
                quad[(u, u + 1)] = float(rng.uniform(-0.4, 0.4))
            if r + 1 < 5:
                quad[(u, u + 5)] = float(rng.uniform(-0.4, 0.4))
    qubo = QUBOProblem(n_vars=n, linear=linear, quad=quad, const=5.0, metadata={"encoding": "fusion_move_binary"})

    res_ideal = run_qaoa_aer(qubo, reps=1, shots=512, noisy=False, seed=42)
    res_noisy = run_qaoa_aer(qubo, reps=1, shots=512, noisy=True, seed=42)
    assert res_ideal.n_qubits == 25
    assert res_noisy.n_qubits == 25
    assert res_ideal.best_energy < qubo.evaluate(np.zeros(n, dtype=np.uint8)) + 1e-6
