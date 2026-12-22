"""Classical QUBO solvers on the EXACT same QUBO instances: Exact, Simulated Annealing, ICM."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from stereo_qaoa.quantum.qubo import QUBOProblem


@dataclass
class QUBOSolution:
    solver: str
    best_x: np.ndarray     # (n_vars,) uint8 in {0, 1}
    best_energy: float
    runtime_ms: float
    extra: dict


def solve_qubo_exact(qubo: QUBOProblem, max_n: int = 20) -> QUBOSolution:
    """Exact global optimum by vectorized exhaustive enumeration over all 2^n states."""
    n = qubo.n_vars
    if n > max_n:
        raise ValueError(f"Exact solver limited to n <= {max_n} (got n={n})")

    t0 = time.perf_counter()
    num_states = 1 << n
    # Process in chunks of 65536 states to keep memory tiny
    chunk = min(num_states, 65536)
    shifts = np.arange(n, dtype=np.uint32)

    best_e = np.inf
    best_idx = 0
    worst_e = -np.inf
    sum_e = 0.0

    for start in range(0, num_states, chunk):
        end = min(start + chunk, num_states)
        ids = np.arange(start, end, dtype=np.uint32)
        bits = ((ids[:, None] >> shifts[None, :]) & 1).astype(np.float64)
        energies = qubo.evaluate_batch(bits)
        loc_min = int(np.argmin(energies))
        if float(energies[loc_min]) < best_e:
            best_e = float(energies[loc_min])
            best_idx = start + loc_min
        worst_e = max(worst_e, float(np.max(energies)))
        sum_e += float(np.sum(energies))

    best_x = ((best_idx >> shifts) & 1).astype(np.uint8)
    ms = (time.perf_counter() - t0) * 1000.0
    return QUBOSolution(
        solver="Exact_BruteForce",
        best_x=best_x,
        best_energy=best_e,
        runtime_ms=round(ms, 3),
        extra={
            "mean_random_energy": sum_e / float(num_states),
            "worst_energy": worst_e,
            "num_states": num_states,
        },
    )


def _build_adj(qubo: QUBOProblem) -> list[list[tuple[int, float]]]:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(qubo.n_vars)]
    for (i, j), w in qubo.quad.items():
        adj[i].append((j, w))
        adj[j].append((i, w))
    return adj


def solve_qubo_icm(qubo: QUBOProblem, init_x: np.ndarray | None = None, max_sweeps: int = 30) -> QUBOSolution:
    """Deterministic Iterated Conditional Modes (coordinate descent) on QUBO."""
    t0 = time.perf_counter()
    n = qubo.n_vars
    adj = _build_adj(qubo)
    x = np.zeros(n, dtype=np.int8) if init_x is None else np.asarray(init_x, dtype=np.int8).copy()

    for _ in range(max_sweeps):
        changed = False
        for i in range(n):
            field = qubo.linear[i]
            for j, w in adj[i]:
                if x[j]:
                    field += w
            # Delta E when flipping x[i] -> 1 - x[i]
            delta = field if x[i] == 0 else -field
            if delta < -1e-12:
                x[i] = 1 - x[i]
                changed = True
        if not changed:
            break

    e = qubo.evaluate(x)
    ms = (time.perf_counter() - t0) * 1000.0
    return QUBOSolution(
        solver="Classical_ICM",
        best_x=x.astype(np.uint8),
        best_energy=e,
        runtime_ms=round(ms, 3),
        extra={},
    )


def solve_qubo_sa(
    qubo: QUBOProblem,
    num_reads: int = 32,
    num_sweeps: int = 250,
    t_start: float = 2.0,
    t_end: float = 0.005,
    seed: int = 42,
) -> QUBOSolution:
    """Multi-start Simulated Annealing + greedy polish on the exact QUBO."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = qubo.n_vars
    adj = _build_adj(qubo)
    lin = qubo.linear

    # Scale initial temperature to typical energy scale
    scale = max(float(np.mean(np.abs(lin))) + 1e-6, 0.1)
    T0 = t_start * scale
    T1 = t_end * scale
    temps = np.geomspace(T0, T1, num_sweeps)

    best_x = np.zeros(n, dtype=np.int8)
    best_e = qubo.evaluate(best_x)

    for r in range(num_reads):
        if r == 0:
            x = np.zeros(n, dtype=np.int8)
        elif r == 1:
            x = (lin < 0).astype(np.int8)
        else:
            x = rng.integers(0, 2, size=n, dtype=np.int8)

        e = qubo.evaluate(x)
        for T in temps:
            inv_T = 1.0 / T
            for i in rng.permutation(n):
                field = lin[i]
                for j, w in adj[i]:
                    if x[j]:
                        field += w
                delta = field if x[i] == 0 else -field
                if delta <= 0.0 or rng.random() < np.exp(-delta * inv_T):
                    x[i] = 1 - x[i]
                    e += delta
                    if e < best_e - 1e-12:
                        best_e = e
                        best_x = x.copy()

    # Final exact greedy polish from best state
    polished = solve_qubo_icm(qubo, init_x=best_x)
    if polished.best_energy < best_e:
        best_e = polished.best_energy
        best_x = polished.best_x.astype(np.int8)

    ms = (time.perf_counter() - t0) * 1000.0
    return QUBOSolution(
        solver="Classical_SA",
        best_x=best_x.astype(np.uint8),
        best_energy=float(best_e),
        runtime_ms=round(ms, 3),
        extra={"num_reads": num_reads, "num_sweeps": num_sweeps},
    )
