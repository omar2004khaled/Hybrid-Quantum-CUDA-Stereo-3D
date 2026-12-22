"""Phase 5A: Authenticate with IBM Quantum (local credentials only), inspect backends/quota,
transpile real stereo 25-qubit QAOA circuits, and estimate QPU resource consumption.

Optionally runs a tiny 1-circuit verification probe when --run-probe is specified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.pipeline.cuda_backend import aggregate_region_costs_cuda, compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.quantum.exact_and_classical_qubo import solve_qubo_exact
from stereo_qaoa.quantum.ibm_hardware import (
    connect_ibm_service,
    execute_batch_on_ibm_qpu,
    inspect_ibm_account_and_backends,
    transpile_and_estimate_qpu_cost,
)
from stereo_qaoa.quantum.qaoa_solver import run_qaoa_aer
from stereo_qaoa.quantum.qubo import (
    OverlappingTile,
    build_fusion_move_tile_qubo,
    build_lattice_superpixels,
    build_overlapping_tiles,
    extract_candidate_modes,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect IBM Quantum access and estimate stereo QAOA QPU cost.")
    parser.add_argument("--backend", type=str, default=None, help="Specific IBM backend name (default: least busy).")
    parser.add_argument("--run-probe", action="store_true", help="Run a tiny 1-tile 9-qubit hardware verification test.")
    parser.add_argument("--probe-shots", type=int, default=512, help="Shots for tiny hardware verification probe.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((root / "configs" / "datasets.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    out_dir = root / "outputs" / "ibm_qpu_logs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 5A: Checking IBM Quantum Account, Backends & Quota ===")
    acct_info = inspect_ibm_account_and_backends()
    print(json.dumps(acct_info, indent=2, default=str))

    service = connect_ibm_service()
    if args.backend:
        backend = service.backend(args.backend)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=25)
    print(f"\nSelected IBM QPU Backend: {backend.name} ({backend.num_qubits} qubits)")

    # Build real Motorcycle 25-qubit tiles to get EXACT transpiled ISA stats & cost estimate
    sc0 = ds_cfg["scenes"][0]
    scene = load_and_preprocess_scene(
        scene_id=sc0["id"],
        dataset=sc0["dataset"],
        scene_dir=root / sc0["dir"],
        target_width=int(ds_cfg["target_width"]),
        left_name=sc0["left"],
        right_name=sc0["right"],
        disp_name=sc0["disp_gt"],
        calib_name=sc0["calib"],
        baseline_unit=sc0["baseline_unit"],
    )
    cost_vol, _, _, _ = compute_cost_volume_cuda(
        scene.left_rect, scene.right_rect, scene.num_disp, **exp_cfg["cost_volume"]
    )
    hq = exp_cfg["hybrid_quantum"]
    en_p = exp_cfg["energy"]
    graph = build_lattice_superpixels(
        scene.left_rect,
        grid_rows=int(hq["grid_rows"]),
        grid_cols=int(hq["grid_cols"]),
        sigma_color=float(en_p["sigma_color_region"]),
    )
    reg_costs, _, _ = aggregate_region_costs_cuda(cost_vol, graph.labels, graph.num_regions)
    cands = extract_candidate_modes(reg_costs, graph, top_k=4, min_sep=int(hq["candidate_min_sep"]))
    tiles = build_overlapping_tiles(
        int(hq["grid_rows"]), int(hq["grid_cols"]),
        int(hq["tile_rows"]), int(hq["tile_cols"]),
        int(hq["tile_stride_r"]), int(hq["tile_stride_c"]),
    )
    qubos = [
        build_fusion_move_tile_qubo(
            t.node_ids, cands[:, 0], cands[:, 1], cands[:, 0], reg_costs, graph,
            lam_reg=float(en_p["lam_region"]), tau_smooth=float(en_p["tau_smooth_region"]),
        )
        for t in tiles
    ]

    est_1_round = transpile_and_estimate_qpu_cost(
        backend, qubos, reps=int(hq["qaoa_reps"]), shots=int(hq["shots_qpu"]), optimization_level=3
    )
    print("\n=== Transpiled ISA Estimate (1 Full-Image Round = 12 x 25-qubit tiles, 100% coverage) ===")
    print(json.dumps(est_1_round, indent=2))

    report = {
        "account_and_backends": acct_info,
        "selected_backend": backend.name,
        "estimate_1_round_12_tiles": est_1_round,
        "estimate_2_rounds_24_tiles_per_scene_seconds": [
            round(est_1_round["estimated_qpu_seconds_range"][0] * 2.0, 1),
            round(est_1_round["estimated_qpu_seconds_range"][1] * 2.0, 1),
        ],
        "estimate_all_3_scenes_2_rounds_seconds": [
            round(est_1_round["estimated_qpu_seconds_range"][0] * 6.0, 1),
            round(est_1_round["estimated_qpu_seconds_range"][1] * 6.0, 1),
        ],
    }

    if args.run_probe:
        print("\n=== Running Tiny 1-Tile 9-Qubit Hardware Verification Probe ===")
        nodes_3x3 = np.array([r * 17 + c for r in range(5, 8) for c in range(7, 10)], dtype=np.int32)
        probe_qubo = build_fusion_move_tile_qubo(
            nodes_3x3, cands[:, 0], cands[:, 1], cands[:, 0], reg_costs, graph,
            lam_reg=float(en_p["lam_region"]), tau_smooth=float(en_p["tau_smooth_region"]),
        )
        ex = solve_qubo_exact(probe_qubo)
        ideal = run_qaoa_aer(probe_qubo, reps=1, shots=args.probe_shots, noisy=False, seed=42)
        noisy = run_qaoa_aer(probe_qubo, reps=1, shots=args.probe_shots, noisy=True, seed=42)

        probe_tile = OverlappingTile(0, 0, 0, 0, nodes_3x3, (3, 3))
        sols, bmeta = execute_batch_on_ibm_qpu(
            backend=backend,
            batch=[(probe_tile, probe_qubo)],
            round_idx=0,
            color_idx=0,
            reps=1,
            shots=args.probe_shots,
            optimization_level=3,
            log_dir=out_dir / "probe",
            scene_id="Motorcycle_probe9q",
        )
        qpu_x, qpu_e, qpu_meta = sols[0]
        probe_summary = {
            "exact_energy": round(ex.best_energy, 6),
            "random_mean_energy": round(ex.extra["mean_random_energy"], 6),
            "ideal_sim_best_energy": round(ideal.best_energy, 6),
            "ideal_sim_mean_energy": round(ideal.mean_energy, 6),
            "noisy_sim_best_energy": round(noisy.best_energy, 6),
            "noisy_sim_mean_energy": round(noisy.mean_energy, 6),
            "real_qpu_best_energy": round(qpu_e, 6),
            "real_qpu_mean_energy": qpu_meta["mean_energy"],
            "real_qpu_job": bmeta["ibm_job"],
        }
        print("\n[Probe Comparison: Exact vs Ideal Sim vs Noisy Sim vs Real IBM QPU]")
        print(json.dumps(probe_summary, indent=2))
        report["probe_9q"] = probe_summary

    (out_dir / "ibm_feasibility_and_probe.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nSaved feasibility report to {out_dir / 'ibm_feasibility_and_probe.json'}")


if __name__ == "__main__":
    main()
