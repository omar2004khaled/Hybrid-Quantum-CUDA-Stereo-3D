"""IBM Quantum Hardware Integration via qiskit-ibm-runtime SamplerV2 (local credentials only).

SECURITY: Credentials are NEVER hardcoded, printed, logged, or stored inside this repository.
Authentication reads strictly from locally saved Qiskit config (~/.qiskit/qiskit-ibm.json).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from stereo_qaoa.quantum.qaoa_solver import (
    build_qaoa_circuit,
    decode_counts_to_qubo,
    optimize_p1_qaoa_angles,
)
from stereo_qaoa.quantum.qubo import OverlappingTile, QUBOProblem


def connect_ibm_service(instance: Optional[str] = None) -> QiskitRuntimeService:
    """Connect to IBM Quantum Platform using locally stored credentials only."""
    kwargs: dict[str, Any] = {}
    if instance:
        kwargs["instance"] = instance
    return QiskitRuntimeService(**kwargs)


def inspect_ibm_account_and_backends(instance: Optional[str] = None) -> dict[str, Any]:
    """Query IBM Quantum instances, real QPU backends, queues, qubits, connectivity, and remaining quota.

    Sanitizes all output to ensure zero tokens or credentials ever appear in logs.
    """
    service = connect_ibm_service(instance=instance)

    # Active account metadata (redact token!)
    acct = service.active_account() or {}
    safe_account = {
        "channel": acct.get("channel"),
        "url": acct.get("url"),
        "instance": acct.get("instance"),
        "region": acct.get("region"),
        "token_redacted": bool(acct.get("token")),
    }

    # Available instances
    instances_safe = []
    try:
        for inst in service.instances():
            if isinstance(inst, dict):
                instances_safe.append(
                    {
                        "name": inst.get("name"),
                        "plan": inst.get("plan"),
                        "crn_suffix": str(inst.get("crn", ""))[-16:] if inst.get("crn") else None,
                    }
                )
            else:
                instances_safe.append({"info": str(inst)})
    except Exception as exc:
        instances_safe.append({"warning": f"could not list instances: {exc}"})

    # Remaining usage / quota
    usage_info: Any = None
    try:
        usage_info = service.usage()
    except Exception as exc:
        usage_info = {"warning": f"usage() unavailable: {exc}"}

    # Real QPU backends
    backends_info = []
    for b in service.backends(simulator=False):
        try:
            st = b.status()
            cfg = b.configuration()
            cm = b.coupling_map
            deg = {}
            if cm is not None:
                for u, v in cm.get_edges():
                    deg[u] = deg.get(u, 0) + 1
            max_deg = max(deg.values()) if deg else 0
            basis = list(b.operation_names) if hasattr(b, "operation_names") else list(getattr(cfg, "basis_gates", []))
            backends_info.append(
                {
                    "name": b.name,
                    "num_qubits": int(b.num_qubits),
                    "operational": bool(st.operational),
                    "status_msg": str(st.status_msg),
                    "pending_jobs": int(st.pending_jobs),
                    "processor_type": getattr(cfg, "processor_type", None),
                    "basis_gates": basis[:12],
                    "coupling_edges": len(cm.get_edges()) if cm is not None else 0,
                    "max_qubit_degree": max_deg,
                }
            )
        except Exception as exc:
            backends_info.append({"name": b.name, "error": str(exc)})

    backends_info.sort(key=lambda x: (not x.get("operational", False), x.get("pending_jobs", 999999)))

    return {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "account": safe_account,
        "instances": instances_safe,
        "usage": usage_info,
        "real_qpu_backends": backends_info,
    }


def transpile_and_estimate_qpu_cost(
    backend,
    qubos: list[QUBOProblem],
    reps: int = 1,
    shots: int = 1024,
    optimization_level: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Transpile QAOA circuits for a real IBM backend and estimate ISA metrics + QPU runtime."""
    pm = generate_preset_pass_manager(
        backend=backend, optimization_level=optimization_level, seed_transpiler=seed
    )
    depths = []
    two_q_counts = []
    two_q_depths = []
    total_gates = []
    t0 = time.perf_counter()

    for qubo in qubos:
        h, J, offset = qubo.to_ising()
        g1, b1, _, _ = optimize_p1_qaoa_angles(h, J, offset)
        gammas = [g1] if reps == 1 else [g1 * (k + 0.5) / reps for k in range(reps)]
        betas = [b1] if reps == 1 else [b1 * (1.0 - (k + 0.5) / reps) for k in range(reps)]
        qc = build_qaoa_circuit(h, J, gammas, betas, measure=True)
        isa = pm.run(qc)
        depths.append(int(isa.depth()))
        two_q_depths.append(int(isa.depth(lambda inst: len(inst.qubits) == 2)))
        ops = isa.count_ops()
        n_2q = int(ops.get("cz", 0) + ops.get("ecr", 0) + ops.get("cx", 0))
        two_q_counts.append(n_2q)
        total_gates.append(int(sum(ops.values())))

    transpile_s = time.perf_counter() - t0
    n_circ = len(qubos)
    # Conservative Heron empirical QPU usage estimate (~0.35s - 0.85s per 1024-shot 25q ISA circuit + ~1.5s job overhead)
    est_qpu_s_low = n_circ * (shots / 1024.0) * 0.35 + 1.0
    est_qpu_s_high = n_circ * (shots / 1024.0) * 0.85 + 2.5

    return {
        "backend": backend.name,
        "num_circuits": n_circ,
        "logical_qubits_per_circuit": qubos[0].n_vars if qubos else 0,
        "shots_per_circuit": shots,
        "total_shots": n_circ * shots,
        "isa_depth_mean": round(float(np.mean(depths)), 1),
        "isa_depth_max": int(np.max(depths)),
        "isa_2q_depth_mean": round(float(np.mean(two_q_depths)), 1),
        "isa_2q_depth_max": int(np.max(two_q_depths)),
        "isa_2q_gates_mean": round(float(np.mean(two_q_counts)), 1),
        "isa_total_gates_mean": round(float(np.mean(total_gates)), 1),
        "transpile_wall_s": round(transpile_s, 3),
        "estimated_qpu_seconds_range": [round(est_qpu_s_low, 1), round(est_qpu_s_high, 1)],
    }


def _extract_pub_counts(pub_result) -> dict[str, int]:
    """Extract bitstring counts robustly from a SamplerV2 PubResult."""
    data = pub_result.data
    for reg_name in ("meas", "c"):
        if hasattr(data, reg_name):
            return dict(getattr(data, reg_name).get_counts())
    # Generic fallback: pick first BitArray field
    for field_name in dir(data):
        if field_name.startswith("_"):
            continue
        obj = getattr(data, field_name)
        if hasattr(obj, "get_counts"):
            return dict(obj.get_counts())
    raise RuntimeError("Could not locate measurement register in SamplerV2 PubResult")


def execute_batch_on_ibm_qpu(
    backend,
    batch: list[tuple[OverlappingTile, QUBOProblem]],
    round_idx: int,
    color_idx: int,
    reps: int = 1,
    shots: int = 1024,
    optimization_level: int = 3,
    log_dir: Optional[Path] = None,
    scene_id: str = "scene",
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, float, dict]], dict]:
    """Transpile and execute a conflict-free color batch of tile QAOA circuits on a real IBM QPU.

    Submits all tiles in `batch` together in ONE SamplerV2 job to minimize QPU overhead and queue waits.
    Archives complete hardware telemetry (job_id, backend, ISA depths/gates, counts, usage) to log_dir.
    """
    pm = generate_preset_pass_manager(
        backend=backend, optimization_level=optimization_level, seed_transpiler=seed + round_idx * 10 + color_idx
    )

    t_prep0 = time.perf_counter()
    isa_circuits = []
    circ_meta = []
    angle_opt_ms_tot = 0.0

    for tile, qubo in batch:
        h, J, offset = qubo.to_ising()
        g1, b1, exp_e, opt_ms = optimize_p1_qaoa_angles(h, J, offset)
        angle_opt_ms_tot += opt_ms
        gammas = [g1] if reps == 1 else [g1 * (k + 0.5) / reps for k in range(reps)]
        betas = [b1] if reps == 1 else [b1 * (1.0 - (k + 0.5) / reps) for k in range(reps)]

        qc = build_qaoa_circuit(h, J, gammas, betas, measure=True)
        isa_qc = pm.run(qc)
        ops = isa_qc.count_ops()
        isa_circuits.append(isa_qc)
        circ_meta.append(
            {
                "tile_id": int(tile.tile_id),
                "n_logical_qubits": int(qubo.n_vars),
                "gammas": [float(g) for g in gammas],
                "betas": [float(b) for b in betas],
                "analytical_expected_energy": float(exp_e),
                "logical_depth": int(qc.depth()),
                "isa_depth": int(isa_qc.depth()),
                "isa_2q_depth": int(isa_qc.depth(lambda inst: len(inst.qubits) == 2)),
                "isa_2q_gates": int(ops.get("cz", 0) + ops.get("ecr", 0) + ops.get("cx", 0)),
                "isa_total_gates": int(sum(ops.values())),
                "isa_ops": {str(k): int(v) for k, v in ops.items()},
            }
        )
    transpile_ms = (time.perf_counter() - t_prep0) * 1000.0 - angle_opt_ms_tot

    # Submit batched SamplerV2 job on real IBM QPU
    t_sub0 = time.perf_counter()
    sampler = SamplerV2(mode=backend)
    # Enable dynamical decoupling on Heron to mitigate idle qubit dephasing
    try:
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = "XY4"
    except Exception:
        pass

    submitted_utc = datetime.now(timezone.utc).isoformat()
    job = sampler.run(isa_circuits, shots=shots)
    job_id = str(job.job_id())
    print(
        f"    [IBM QPU] Submitted job {job_id} on {backend.name} "
        f"(scene={scene_id}, round={round_idx+1}, batch={color_idx}, circuits={len(isa_circuits)}, shots={shots})"
    )

    result = job.result()
    wall_qpu_ms = (time.perf_counter() - t_sub0) * 1000.0
    completed_utc = datetime.now(timezone.utc).isoformat()
    job_status_str = str(job.status())
    if "DONE" not in job_status_str.upper():
        raise RuntimeError(f"IBM QPU job {job_id} did not finish DONE (status={job_status_str})")

    # Extract official IBM QPU usage (seconds), actual RUs, and exact timestamps (wait up to 10s if billing finalizing)
    qpu_usage_s = None
    actual_ru = None
    job_metrics_safe = {}
    for _attempt in range(5):
        try:
            u_raw = job.usage()
            if u_raw is not None and float(u_raw) > 0:
                qpu_usage_s = float(u_raw)
        except Exception:
            pass
        try:
            jm = job.metrics()
            if isinstance(jm, dict):
                u_obj = jm.get("usage") or {}
                if isinstance(u_obj, dict):
                    if u_obj.get("qpu_charge_time_seconds"):
                        qpu_usage_s = float(u_obj["qpu_charge_time_seconds"])
                    if u_obj.get("value") is not None:
                        actual_ru = float(u_obj["value"])
                job_metrics_safe = {
                    "usage": u_obj,
                    "timestamps": jm.get("timestamps"),
                    "qiskit_version": jm.get("qiskit_version"),
                }
                if isinstance(u_obj, dict) and u_obj.get("status") == "complete" and qpu_usage_s is not None:
                    break
        except Exception:
            pass
        time.sleep(2.0)

    # Parse exact hardware active window vs queue wait from IBM server timestamps
    qpu_active_s = None
    queue_wait_s = None
    ts = job_metrics_safe.get("timestamps") or {}
    try:
        if ts.get("created") and ts.get("running") and ts.get("finished"):
            t_cr = datetime.fromisoformat(str(ts["created"]).replace("Z", "+00:00"))
            t_ru = datetime.fromisoformat(str(ts["running"]).replace("Z", "+00:00"))
            t_fi = datetime.fromisoformat(str(ts["finished"]).replace("Z", "+00:00"))
            queue_wait_s = round(max(0.0, (t_ru - t_cr).total_seconds()), 3)
            qpu_active_s = round(max(0.0, (t_fi - t_ru).total_seconds()), 3)
    except Exception:
        pass

    # Decode every PUB result and strictly verify shot counts
    solutions = []
    archived_pubs = []
    decode_ms_tot = 0.0

    for idx, ((tile, qubo), cmeta) in enumerate(zip(batch, circ_meta)):
        counts = _extract_pub_counts(result[idx])
        returned_shots = int(sum(counts.values()))
        if returned_shots != shots:
            raise RuntimeError(
                f"Shot count mismatch on job {job_id} pub {idx}: expected {shots}, got {returned_shots}"
            )
        best_x, best_e, mean_e, feas_pct, dec_ms = decode_counts_to_qubo(counts, qubo)
        decode_ms_tot += dec_ms
        # Top-15 most frequent bitstrings for compact audit log + full counts saved to disk
        top_counts = dict(sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:15])
        solutions.append(
            (
                best_x,
                best_e,
                {
                    "backend": backend.name,
                    "job_id": job_id,
                    "job_status": job_status_str,
                    "mean_energy": round(mean_e, 6),
                    "analytical_expected_energy": round(cmeta["analytical_expected_energy"], 6),
                    "isa_depth": cmeta["isa_depth"],
                    "isa_2q_depth": cmeta["isa_2q_depth"],
                    "isa_2q_gates": cmeta["isa_2q_gates"],
                    "feasible_shot_pct": feas_pct,
                    "shots": returned_shots,
                },
            )
        )
        archived_pubs.append(
            {
                **cmeta,
                "shots": returned_shots,
                "best_energy": float(best_e),
                "mean_energy": float(mean_e),
                "feasible_shot_pct": float(feas_pct),
                "unique_bitstrings": len(counts),
                "top_counts": top_counts,
                "all_counts": counts,
            }
        )

    job_record = {
        "scene_id": scene_id,
        "round": round_idx + 1,
        "color_batch": color_idx,
        "backend": backend.name,
        "backend_num_qubits": int(backend.num_qubits),
        "job_id": job_id,
        "job_status": job_status_str,
        "submitted_utc": submitted_utc,
        "completed_utc": completed_utc,
        "shots_per_circuit": shots,
        "num_circuits": len(isa_circuits),
        "qpu_usage_seconds": qpu_usage_s,
        "actual_ru": actual_ru,
        "qpu_active_window_seconds": qpu_active_s,
        "queue_wait_seconds": queue_wait_s,
        "wall_roundtrip_ms": round(wall_qpu_ms, 2),
        "transpile_ms": round(transpile_ms, 2),
        "angle_opt_ms": round(angle_opt_ms_tot, 2),
        "decode_ms": round(decode_ms_tot, 2),
        "job_metrics": job_metrics_safe,
        "pubs": archived_pubs,
    }

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{scene_id}_r{round_idx+1}_b{color_idx}_{backend.name}_{job_id}.json"
        (log_dir / fname).write_text(json.dumps(job_record, indent=2), encoding="utf-8")

    # Separate QPU execution time from network/queue communication time honestly
    qpu_exec_ms = (qpu_usage_s * 1000.0) if (qpu_usage_s is not None and qpu_usage_s > 0) else wall_qpu_ms
    comm_and_queue_ms = max(0.0, wall_qpu_ms - qpu_exec_ms) + transpile_ms

    batch_meta = {
        "batch_exec_ms": qpu_exec_ms,
        "angle_opt_ms": angle_opt_ms_tot,
        "decode_ms": decode_ms_tot,
        "comm_ms": comm_and_queue_ms,
        "ibm_job": {
            "scene_id": scene_id,
            "round": round_idx + 1,
            "color_batch": color_idx,
            "backend": backend.name,
            "job_id": job_id,
            "job_status": job_status_str,
            "submitted_utc": submitted_utc,
            "completed_utc": completed_utc,
            "num_circuits": len(isa_circuits),
            "shots": shots,
            "qpu_usage_seconds": qpu_usage_s,
            "actual_ru": actual_ru,
            "qpu_active_window_seconds": qpu_active_s,
            "queue_wait_seconds": queue_wait_s,
            "wall_roundtrip_ms": round(wall_qpu_ms, 2),
            "transpile_ms": round(transpile_ms, 2),
            "isa_depth_mean": round(float(np.mean([c["isa_depth"] for c in circ_meta])), 1),
            "isa_2q_depth_mean": round(float(np.mean([c["isa_2q_depth"] for c in circ_meta])), 1),
            "isa_2q_gates_mean": round(float(np.mean([c["isa_2q_gates"] for c in circ_meta])), 1),
        },
    }
    return solutions, batch_meta


def make_ibm_qpu_batch_solver(
    backend,
    scene_id: str,
    reps: int = 1,
    shots: int = 1024,
    optimization_level: int = 3,
    log_dir: Optional[Path] = None,
    seed: int = 42,
):
    """Factory returning a BatchQUBOSolverFn executing every tile batch on a real IBM QPU."""

    def _solve(batch: list[tuple[OverlappingTile, QUBOProblem]], round_idx: int, color_idx: int):
        return execute_batch_on_ibm_qpu(
            backend=backend,
            batch=batch,
            round_idx=round_idx,
            color_idx=color_idx,
            reps=reps,
            shots=shots,
            optimization_level=optimization_level,
            log_dir=log_dir,
            scene_id=scene_id,
            seed=seed,
        )

    return _solve


def make_ibm_qpu_batch_solver_v2(
    backend,
    scene_id: str,
    reps: int = 1,
    shots: int = 1024,
    optimization_level: int = 3,
    log_dir: Optional[Path] = None,
    seed: int = 42,
):
    """Factory returning a v2 hierarchical BatchSolverV2 tagged by scale_name."""

    def _solve(batch: list[tuple[OverlappingTile, QUBOProblem]], scale_name: str, round_idx: int, color_idx: int):
        sols, meta = execute_batch_on_ibm_qpu(
            backend=backend,
            batch=batch,
            round_idx=round_idx,
            color_idx=color_idx,
            reps=reps,
            shots=shots,
            optimization_level=optimization_level,
            log_dir=log_dir,
            scene_id=f"{scene_id}_{scale_name}",
            seed=seed + (0 if scale_name == "coarse" else 500),
        )
        if "ibm_job" in meta:
            meta["ibm_job"]["scale_name"] = scale_name
        return sols, meta

    return _solve
