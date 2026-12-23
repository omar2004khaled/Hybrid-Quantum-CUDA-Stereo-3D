"""Phase 5-6: Preflight, budget-protected probe, and full-image multi-scene execution of the
winning v2 higher-resolution hierarchical QAOA stereo formulation on actual IBM Heron hardware.

Strictly verifies:
  - Live authentication & remaining monthly RUs before every scene
  - Real ISA transpilation (depth, 2Q depth, CZ count)
  - Budget reserve guard (stops if remaining quota would drop below --reserve-ru)
  - 100% real-QPU execution with zero simulator/classical fallbacks
  - Complete per-job archival (job ID, backend, status, timestamps, ISA ops, counts, actual RUs)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.evaluation.metrics_v2 import evaluate_disparity_extended
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.quantum.exact_and_classical_qubo import solve_qubo_sa
from stereo_qaoa.quantum.ibm_hardware import (
    connect_ibm_service,
    execute_batch_on_ibm_qpu,
    make_ibm_qpu_batch_solver_v2,
    transpile_and_estimate_qpu_cost,
)
from stereo_qaoa.quantum.qaoa_solver import run_qaoa_aer
from stereo_qaoa.quantum.qubo import build_lattice_superpixels, build_overlapping_tiles, extract_candidate_modes
from stereo_qaoa.quantum.v2_hierarchical import (
    ScaleSpec,
    aggregate_lrc_weighted_region_costs,
    build_weighted_fusion_tile_qubo,
    compute_local_lrc_weights,
    run_v2_hierarchical_stereo,
)


def _safe_usage(svc) -> dict:
    u = svc.usage()
    if isinstance(u, dict) and isinstance(u.get("instance_id"), str):
        u = {**u, "instance_id": "crn:v1:...:" + u["instance_id"][-16:]}
    return u


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute v2 hierarchical QAOA stereo on real IBM Heron QPU.")
    parser.add_argument("--backend", type=str, default=None, help="IBM backend name (default: least busy Heron).")
    parser.add_argument("--probe-only", action="store_true", help="Run only live preflight ISA check + tiny tile probe.")
    parser.add_argument("--scenes", nargs="+", default=["Motorcycle"], help="Scenes to execute on real IBM QPU.")
    parser.add_argument("--shots", type=int, default=1024, help="Shots per circuit on QPU.")
    parser.add_argument("--reserve-ru", type=float, default=3.5, help="Minimum remaining monthly RUs to preserve.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((root / "configs/datasets_v2.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))
    v2_cfg = yaml.safe_load((root / "configs/experiments_v2.yaml").read_text(encoding="utf-8"))

    out_dir = root / "outputs/v2_ibm_qpu"
    jobs_dir = out_dir / "jobs"
    probe_dir = out_dir / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)

    svc = connect_ibm_service()
    usage_start = _safe_usage(svc)
    rem_ru = float(usage_start.get("usage_remaining_ru", 0.0))
    print(f"=== Live IBM Quota Before v2 QPU Run: remaining={rem_ru:.4f} RUs ({usage_start.get('usage_remaining_seconds')} s) ===")

    # Select best operational Heron backend
    if args.backend:
        backend = svc.backend(args.backend)
    else:
        backend = svc.least_busy(operational=True, simulator=False, min_num_qubits=64)
    st = backend.status()
    print(f"Selected Live Heron Backend: {backend.name} ({backend.num_qubits}q, operational={st.operational}, pending={st.pending_jobs})")

    scales = [ScaleSpec(**s) for s in v2_cfg["scales"]]
    cv_p = exp_cfg["cost_volume"]
    en_p = exp_cfg["energy"]
    scene_map = {s["id"]: s for s in ds_cfg["scenes"]}
    target_w = int(ds_cfg["target_width"])

    if args.probe_only:
        # Preflight ISA transpilation & 1-tile probe at the fine-scale tile size on Motorcycle
        sc = scene_map["Motorcycle"]
        scene = load_and_preprocess_scene(
            sc["id"], sc["dataset"], root / sc["dir"], target_w,
            sc["left"], sc["right"], sc["disp_gt"], sc["calib"], sc["baseline_unit"],
        )
        cost_L, cost_R, _, _ = compute_cost_volume_cuda(scene.left_rect, scene.right_rect, scene.num_disp, compute_right=True, **cv_p)
        lrc_mask, _ = compute_local_lrc_weights(cost_L, cost_R, lrc_thresh=2.0)
        fine_spec = scales[-1]
        graph = build_lattice_superpixels(
            scene.left_rect,
            grid_rows=fine_spec.grid_rows,
            grid_cols=fine_spec.grid_cols,
            compactness=fine_spec.compactness,
            sigma_color=25.0,
        )
        reg_costs, u_w, _ = aggregate_lrc_weighted_region_costs(cost_L, graph, lrc_mask=lrc_mask)
        cands = extract_candidate_modes(reg_costs, graph, top_k=4, min_sep=4)
        tiles = build_overlapping_tiles(
            fine_spec.grid_rows, fine_spec.grid_cols, fine_spec.tile_rows, fine_spec.tile_cols, fine_spec.stride_r, fine_spec.stride_c
        )
        # Estimate full fine-scale ISA transpilation across sample tiles
        sample_qubos = [
            build_weighted_fusion_tile_qubo(t.node_ids, cands[:, 0], cands[:, 1], cands[:, 0], reg_costs, u_w, graph, fine_spec.lam_reg, fine_spec.tau_smooth, v2_cfg["penalty_type"])
            for t in tiles[:6]
        ]
        isa_est = transpile_and_estimate_qpu_cost(backend, sample_qubos, reps=int(v2_cfg["qaoa_reps"]), shots=args.shots, optimization_level=3)
        print("Live Fine-Scale ISA Transpilation Summary:", json.dumps(isa_est, indent=2))

        # Run tiny 1-circuit fine-scale tile probe on real hardware (only ~0.04-0.05 RUs!)
        center_tile = tiles[len(tiles) // 2]
        q_probe = build_weighted_fusion_tile_qubo(
            center_tile.node_ids, cands[:, 0], cands[:, 1], cands[:, 0], reg_costs, u_w, graph,
            fine_spec.lam_reg, fine_spec.tau_smooth, v2_cfg["penalty_type"],
        )
        e_stay = q_probe.evaluate(np.zeros(q_probe.n_vars, dtype=np.uint8))
        sa = solve_qubo_sa(q_probe, num_reads=24, num_sweeps=220, seed=42)
        ideal = run_qaoa_aer(q_probe, reps=int(v2_cfg["qaoa_reps"]), shots=args.shots, noisy=False, seed=42)
        noisy = run_qaoa_aer(q_probe, reps=int(v2_cfg["qaoa_reps"]), shots=args.shots, noisy=True, seed=42)

        sols, bmeta = execute_batch_on_ibm_qpu(
            backend=backend,
            batch=[(center_tile, q_probe)],
            round_idx=0,
            color_idx=0,
            reps=int(v2_cfg["qaoa_reps"]),
            shots=args.shots,
            optimization_level=3,
            log_dir=probe_dir,
            scene_id=f"Motorcycle_v2_probe_{q_probe.n_vars}q",
        )
        _, qpu_e, qpu_meta = sols[0]
        usage_after = _safe_usage(svc)

        probe_out = {
            "backend": backend.name,
            "tile_qubits": q_probe.n_vars,
            "fine_grid": [fine_spec.grid_rows, fine_spec.grid_cols],
            "fine_regions": graph.num_regions,
            "fine_tiles_per_round": len(tiles),
            "total_batches_per_scene": sum(4 * s.rounds for s in scales),
            "isa_estimate_sample6": isa_est,
            "e_stay": round(e_stay, 6),
            "sa_best_e": round(sa.best_energy, 6),
            "ideal_best_e": round(ideal.best_energy, 6),
            "ideal_mean_e": round(ideal.mean_energy, 6),
            "noisy_best_e": round(noisy.best_energy, 6),
            "noisy_mean_e": round(noisy.mean_energy, 6),
            "qpu_best_e": round(qpu_e, 6),
            "qpu_mean_e": qpu_meta["mean_energy"],
            "qpu_job": bmeta["ibm_job"],
            "usage_before": usage_start,
            "usage_after": usage_after,
        }
        (out_dir / "v2_preflight_probe.json").write_text(json.dumps(probe_out, indent=2, default=str), encoding="utf-8")
        print("\n=== v2 Hardware Probe Results ===")
        print(json.dumps(probe_out, indent=2, default=str))
        return

    # Full-Image Real-QPU Execution across requested scenes with strict per-scene budget check
    sum_path = out_dir / "v2_ibm_qpu_summary.json"
    summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else {
        "backend": backend.name, "v2_config": v2_cfg, "usage_start": usage_start, "scenes": {}
    }

    # Conservative upper-bound RU estimate per scene (~0.085 RU per 4-color batch job)
    n_batches_per_scene = sum(4 * s.rounds for s in scales)
    est_ru_per_scene_upper = n_batches_per_scene * 0.085

    for sid in args.scenes:
        u_now = _safe_usage(svc)
        rem_now = float(u_now.get("usage_remaining_ru", 0.0))
        print(f"\n[Budget Guard] Scene={sid} | remaining={rem_now:.4f} RUs | est_upper={est_ru_per_scene_upper:.3f} RUs | reserve={args.reserve_ru:.2f} RUs")
        if rem_now - est_ru_per_scene_upper < args.reserve_ru:
            print(f"[BUDGET STOP] Running {sid} could breach reserve ({args.reserve_ru} RUs). Stopping safely.")
            break

        sc = scene_map[sid]
        scene = load_and_preprocess_scene(
            sid, sc["dataset"], root / sc["dir"], target_w,
            sc["left"], sc["right"], sc["disp_gt"], sc["calib"], sc["baseline_unit"],
        )
        cost_L, cost_R, gpu_cost_ms, _ = compute_cost_volume_cuda(
            scene.left_rect, scene.right_rect, scene.num_disp, compute_right=True, **cv_p
        )
        qpu_solver = make_ibm_qpu_batch_solver_v2(
            backend=backend,
            scene_id=sid,
            reps=int(v2_cfg["qaoa_reps"]),
            shots=args.shots,
            optimization_level=3,
            log_dir=jobs_dir,
            seed=int(v2_cfg["seed"]),
        )
        res = run_v2_hierarchical_stereo(
            scene_id=sid,
            left_bgr=scene.left_rect,
            right_bgr=scene.right_rect,
            num_disp=scene.num_disp,
            scales=scales,
            solver_mode="qaoa_ibm_qpu",
            custom_batch_solver=qpu_solver,
            method_label=f"v2_Hybrid_IBM_QPU_{backend.name}",
            use_lrc_confidence=bool(v2_cfg["use_lrc_confidence"]),
            use_slanted_planes=bool(v2_cfg["use_slanted_planes"]),
            penalty_type=str(v2_cfg["penalty_type"]),
            cost_L_precomputed=cost_L,
            cost_R_precomputed=cost_R,
            cost_gpu_ms_precomputed=gpu_cost_ms,
            qaoa_reps=int(v2_cfg["qaoa_reps"]),
            shots=args.shots,
            guided_half_band=int(v2_cfg["guided_half_band"]),
            guided_prior_weight=float(v2_cfg["guided_prior_weight"]),
            seed=int(v2_cfg["seed"]),
        )

        m_raw = evaluate_disparity_extended(
            f"{res.method}_raw", sid, res.raw_disparity, scene.disp_gt, cost_L, scene.left_rect, scene.calib,
            en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
        )
        m_ref = evaluate_disparity_extended(
            res.method, sid, res.refined_disparity, scene.disp_gt, cost_L, scene.left_rect, scene.calib,
            en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
        )
        np.save(out_dir / f"{sid}_disp_v2_ibm_qpu_raw.npy", res.raw_disparity)
        np.save(out_dir / f"{sid}_disp_v2_ibm_qpu_plane.npy", res.plane_disparity)
        np.save(out_dir / f"{sid}_disp_v2_ibm_qpu_refined.npy", res.refined_disparity)

        tot_qpu_s = sum(float(j.get("qpu_usage_seconds") or 0.0) for j in res.hardware_jobs)
        tot_ru = sum(float(j.get("actual_ru") or 0.0) for j in res.hardware_jobs)
        tot_wall_qpu_s = sum(float(j.get("wall_roundtrip_ms") or 0.0) for j in res.hardware_jobs) / 1000.0
        tot_transpile_s = sum(float(j.get("transpile_ms") or 0.0) for j in res.hardware_jobs) / 1000.0
        tot_queue_s = sum(float(j.get("queue_wait_seconds") or 0.0) for j in res.hardware_jobs)
        tot_active_s = sum(float(j.get("qpu_active_window_seconds") or 0.0) for j in res.hardware_jobs)

        print(
            f"  [REAL IBM QPU {backend.name}] {sid} | coarse={res.coarse_regions_optimized}/{res.coarse_regions_total}, "
            f"fine={res.fine_regions_optimized}/{res.fine_regions_total} | "
            f"E_fine: {res.fine_energy_init:.1f}->{res.fine_energy_final:.1f} | "
            f"RawMAE={m_raw.disp_mae_px:.2f} -> RefMAE={m_ref.disp_mae_px:.3f}px | "
            f"Bad2={m_ref.bad_2px_pct:.2f}% | Z_MAE={m_ref.depth_mae_m:.4f}m | "
            f"QPU={tot_qpu_s:.1f}s ({tot_ru:.4f} RU) across {len(res.hardware_jobs)} DONE jobs"
        )

        summary["scenes"][sid] = {
            "backend": backend.name,
            "method": res.method,
            "coarse_regions": [res.coarse_regions_optimized, res.coarse_regions_total],
            "fine_regions": [res.fine_regions_optimized, res.fine_regions_total],
            "total_circuits": res.total_circuits_executed,
            "total_jobs": len(res.hardware_jobs),
            "total_qpu_billed_s": round(tot_qpu_s, 3),
            "total_qpu_active_s": round(tot_active_s, 3),
            "total_queue_wait_s": round(tot_queue_s, 3),
            "total_cloud_wall_s": round(tot_wall_qpu_s, 2),
            "total_transpile_s": round(tot_transpile_s, 3),
            "total_actual_ru": round(tot_ru, 6),
            "fine_energy_init": res.fine_energy_init,
            "fine_energy_final": res.fine_energy_final,
            "timings_ms": res.timings_ms,
            "scale_logs": res.scale_logs,
            "hardware_jobs": res.hardware_jobs,
            "metrics_raw": m_raw.to_dict(),
            "metrics_refined": m_ref.to_dict(),
        }
        summary["usage_latest"] = _safe_usage(svc)
        sum_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(f"\nSaved Phase 5-6 v2 real IBM QPU summary to {sum_path}")


if __name__ == "__main__":
    main()
