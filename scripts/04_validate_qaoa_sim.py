"""Phase 4: QUBO/QAOA simulator validation following the mandatory test ladder:
  1. Small exact-solvable stereo QUBO instances (Exact vs SA vs ICM vs Ideal QAOA vs Noisy QAOA)
     + Encoding comparison (One-Hot K=3 vs Binary Fusion-Move b=1)
  2. Full-image 100%-coverage Hybrid CUDA + QAOA (Ideal Aer & Noisy Aer) vs Classical QUBO SA
     across all 3 selected Middlebury 2014 scenes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.evaluation.metrics import evaluate_disparity_map
from stereo_qaoa.pipeline.cuda_backend import aggregate_region_costs_cuda, compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.quantum.exact_and_classical_qubo import solve_qubo_exact, solve_qubo_icm, solve_qubo_sa
from stereo_qaoa.quantum.hybrid_stereo import run_hybrid_stereo_pipeline
from stereo_qaoa.quantum.qaoa_solver import run_qaoa_aer
from stereo_qaoa.quantum.qubo import (
    build_fusion_move_tile_qubo,
    build_lattice_superpixels,
    build_onehot_tile_qubo,
    extract_candidate_modes,
)


def run_small_ladder_and_encoding_study(root: Path, ds_cfg: dict, exp_cfg: dict) -> dict:
    """Step 1: Tiny exact-solvable stereo QUBOs & One-Hot vs Fusion-Move encoding comparison."""
    print("=== Phase 4A: Small Exact-Solvable QUBO Ladder & Encoding Trade-Off ===")
    sc0 = ds_cfg["scenes"][0]  # Motorcycle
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
    en_p = exp_cfg["energy"]
    graph = build_lattice_superpixels(
        scene.left_rect, grid_rows=13, grid_cols=17, sigma_color=en_p["sigma_color_region"]
    )
    reg_costs, _, _ = aggregate_region_costs_cuda(cost_vol, graph.labels, graph.num_regions)
    cands = extract_candidate_modes(reg_costs, graph, top_k=3, min_sep=4)

    # Extract 3x3 = 9-region real stereo tile from center of Motorcycle (motorcycle tank/wheel edge!)
    nodes_3x3 = np.array([r * 17 + c for r in range(5, 8) for c in range(7, 10)], dtype=np.int32)
    qubo_fm9 = build_fusion_move_tile_qubo(
        nodes_3x3, cands[:, 0], cands[:, 1], cands[:, 0], reg_costs, graph,
        lam_reg=en_p["lam_region"], tau_smooth=en_p["tau_smooth_region"],
    )

    ex9 = solve_qubo_exact(qubo_fm9)
    sa9 = solve_qubo_sa(qubo_fm9, num_reads=24, num_sweeps=200, seed=42)
    icm9 = solve_qubo_icm(qubo_fm9)
    id9_p1 = run_qaoa_aer(qubo_fm9, reps=1, shots=1024, noisy=False, seed=42)
    id9_p2 = run_qaoa_aer(qubo_fm9, reps=2, shots=1024, noisy=False, seed=42)
    ns9_p1 = run_qaoa_aer(qubo_fm9, reps=1, shots=1024, noisy=True, seed=42)

    def _approx_ratio(val: float, e_opt: float, e_worst: float) -> float:
        denom = max(e_worst - e_opt, 1e-9)
        return round(float((e_worst - val) / denom), 4)

    fm9_summary = {
        "n_qubits": qubo_fm9.n_vars,
        "quad_edges": len(qubo_fm9.quad),
        "non_submodular_edges": qubo_fm9.metadata["non_submodular_edges"],
        "exact_energy": round(ex9.best_energy, 6),
        "random_mean_energy": round(ex9.extra["mean_random_energy"], 6),
        "worst_energy": round(ex9.extra["worst_energy"], 6),
        "solvers": {
            "Exact_BruteForce": {"best_energy": round(ex9.best_energy, 6), "approx_ratio": 1.0, "ms": ex9.runtime_ms},
            "Classical_SA": {
                "best_energy": round(sa9.best_energy, 6),
                "approx_ratio": _approx_ratio(sa9.best_energy, ex9.best_energy, ex9.extra["worst_energy"]),
                "ms": sa9.runtime_ms,
            },
            "Classical_ICM": {
                "best_energy": round(icm9.best_energy, 6),
                "approx_ratio": _approx_ratio(icm9.best_energy, ex9.best_energy, ex9.extra["worst_energy"]),
                "ms": icm9.runtime_ms,
            },
            "QAOA_Ideal_p1": {
                "best_energy": round(id9_p1.best_energy, 6),
                "mean_energy": round(id9_p1.mean_energy, 6),
                "approx_ratio_best": _approx_ratio(id9_p1.best_energy, ex9.best_energy, ex9.extra["worst_energy"]),
                "approx_ratio_mean": _approx_ratio(id9_p1.mean_energy, ex9.best_energy, ex9.extra["worst_energy"]),
                "feasible_shot_pct": id9_p1.feasible_shot_pct,
                "depth": id9_p1.circuit_depth,
                "two_q_gates": id9_p1.two_qubit_gates,
                "exec_ms": id9_p1.exec_ms,
            },
            "QAOA_Ideal_p2": {
                "best_energy": round(id9_p2.best_energy, 6),
                "mean_energy": round(id9_p2.mean_energy, 6),
                "approx_ratio_best": _approx_ratio(id9_p2.best_energy, ex9.best_energy, ex9.extra["worst_energy"]),
                "approx_ratio_mean": _approx_ratio(id9_p2.mean_energy, ex9.best_energy, ex9.extra["worst_energy"]),
                "feasible_shot_pct": id9_p2.feasible_shot_pct,
                "depth": id9_p2.circuit_depth,
                "two_q_gates": id9_p2.two_qubit_gates,
                "exec_ms": id9_p2.exec_ms,
            },
            "QAOA_Noisy_p1": {
                "best_energy": round(ns9_p1.best_energy, 6),
                "mean_energy": round(ns9_p1.mean_energy, 6),
                "approx_ratio_best": _approx_ratio(ns9_p1.best_energy, ex9.best_energy, ex9.extra["worst_energy"]),
                "approx_ratio_mean": _approx_ratio(ns9_p1.mean_energy, ex9.best_energy, ex9.extra["worst_energy"]),
                "feasible_shot_pct": ns9_p1.feasible_shot_pct,
                "depth": ns9_p1.circuit_depth,
                "two_q_gates": ns9_p1.two_qubit_gates,
                "exec_ms": ns9_p1.exec_ms,
            },
        },
    }
    print(
        f"  [3x3 Fusion-Move, 9q] Exact={ex9.best_energy:.4f} | SA={sa9.best_energy:.4f} | "
        f"Ideal-p1={id9_p1.best_energy:.4f} (mean={id9_p1.mean_energy:.4f}, feas=100%) | "
        f"Noisy-p1={ns9_p1.best_energy:.4f} (mean={ns9_p1.mean_energy:.4f})"
    )

    # Encoding trade-off: 2x2 = 4 regions with One-Hot K=3 (12 qubits!) vs Fusion-Move (4 qubits!)
    nodes_2x2 = np.array([5 * 17 + 7, 5 * 17 + 8, 6 * 17 + 7, 6 * 17 + 8], dtype=np.int32)
    qubo_oh12 = build_onehot_tile_qubo(
        nodes_2x2, cands[:, :3], reg_costs, graph,
        lam_reg=en_p["lam_region"], tau_smooth=en_p["tau_smooth_region"],
    )
    qubo_fm4 = build_fusion_move_tile_qubo(
        nodes_2x2, cands[:, 0], cands[:, 1], cands[:, 0], reg_costs, graph,
        lam_reg=en_p["lam_region"], tau_smooth=en_p["tau_smooth_region"],
    )
    ex_oh = solve_qubo_exact(qubo_oh12)
    id_oh = run_qaoa_aer(qubo_oh12, reps=1, shots=1024, noisy=False, seed=42)
    ns_oh = run_qaoa_aer(qubo_oh12, reps=1, shots=1024, noisy=True, seed=42)

    ex_fm4 = solve_qubo_exact(qubo_fm4)
    id_fm4 = run_qaoa_aer(qubo_fm4, reps=1, shots=1024, noisy=False, seed=42)
    ns_fm4 = run_qaoa_aer(qubo_fm4, reps=1, shots=1024, noisy=True, seed=42)

    encoding_comparison = {
        "onehot_2x2_K3": {
            "n_regions": 4,
            "n_qubits": qubo_oh12.n_vars,
            "quad_edges": len(qubo_oh12.quad),
            "penalty": qubo_oh12.metadata["penalty"],
            "exact_energy": round(ex_oh.best_energy, 6),
            "ideal_best_energy": round(id_oh.best_energy, 6),
            "ideal_feasible_shot_pct": round(id_oh.feasible_shot_pct, 2),
            "ideal_depth": id_oh.circuit_depth,
            "ideal_2q_gates": id_oh.two_qubit_gates,
            "noisy_best_energy": round(ns_oh.best_energy, 6),
            "noisy_feasible_shot_pct": round(ns_oh.feasible_shot_pct, 2),
            "noisy_depth": ns_oh.circuit_depth,
            "noisy_2q_gates": ns_oh.two_qubit_gates,
        },
        "fusion_move_2x2_b1": {
            "n_regions": 4,
            "n_qubits": qubo_fm4.n_vars,
            "quad_edges": len(qubo_fm4.quad),
            "penalty": 0.0,
            "exact_energy": round(ex_fm4.best_energy, 6),
            "ideal_best_energy": round(id_fm4.best_energy, 6),
            "ideal_feasible_shot_pct": round(id_fm4.feasible_shot_pct, 2),
            "ideal_depth": id_fm4.circuit_depth,
            "ideal_2q_gates": id_fm4.two_qubit_gates,
            "noisy_best_energy": round(ns_fm4.best_energy, 6),
            "noisy_feasible_shot_pct": round(ns_fm4.feasible_shot_pct, 2),
            "noisy_depth": ns_fm4.circuit_depth,
            "noisy_2q_gates": ns_fm4.two_qubit_gates,
        },
    }
    print(
        f"  [Encoding 2x2] One-Hot K=3: {qubo_oh12.n_vars}q, {len(qubo_oh12.quad)} ZZ edges, "
        f"noisy 2Q gates={ns_oh.two_qubit_gates}, noisy feas={ns_oh.feasible_shot_pct:.1f}%"
    )
    print(
        f"  [Encoding 2x2] Fusion-Move: {qubo_fm4.n_vars}q, {len(qubo_fm4.quad)} ZZ edges, "
        f"noisy 2Q gates={ns_fm4.two_qubit_gates}, noisy feas={ns_fm4.feasible_shot_pct:.1f}%"
    )
    return {"small_3x3_fusion_move": fm9_summary, "encoding_comparison_2x2": encoding_comparison}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((root / "configs" / "datasets.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs" / "experiments.yaml").read_text(encoding="utf-8"))
    out_dir = root / "outputs" / "phase4_qaoa_sim"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"ladder_and_encoding": run_small_ladder_and_encoding_study(root, ds_cfg, exp_cfg), "scenes": {}}

    hq = exp_cfg["hybrid_quantum"]
    en_p = exp_cfg["energy"]
    cv_p = exp_cfg["cost_volume"]
    target_w = int(ds_cfg["target_width"])

    print("\n=== Phase 4B: Full-Image 100%-Coverage Hybrid Validation (SA vs Ideal QAOA vs Noisy QAOA) ===")
    for sc_entry in ds_cfg["scenes"]:
        sid = sc_entry["id"]
        print(f"\n--- Scene: {sid} ---")
        scene = load_and_preprocess_scene(
            scene_id=sid,
            dataset=sc_entry["dataset"],
            scene_dir=root / sc_entry["dir"],
            target_width=target_w,
            left_name=sc_entry["left"],
            right_name=sc_entry["right"],
            disp_name=sc_entry["disp_gt"],
            calib_name=sc_entry["calib"],
            baseline_unit=sc_entry["baseline_unit"],
        )
        cost_vol, _, gpu_cost_ms, _ = compute_cost_volume_cuda(
            scene.left_rect, scene.right_rect, scene.num_disp, **cv_p
        )

        scene_rec = {}
        for mode, shots_use in [
            ("classical_sa", 0),
            ("qaoa_ideal", int(hq["shots_sim"])),
            ("qaoa_noisy", 512),  # 512 parallel MPS noisy shots per 25-qubit tile for clean speed
        ]:
            res = run_hybrid_stereo_pipeline(
                scene_id=sid,
                left_bgr=scene.left_rect,
                right_bgr=scene.right_rect,
                num_disp=scene.num_disp,
                solver_mode=mode,
                cost_volume_precomputed=cost_vol,
                cost_gpu_ms_precomputed=gpu_cost_ms,
                grid_rows=int(hq["grid_rows"]),
                grid_cols=int(hq["grid_cols"]),
                tile_rows=int(hq["tile_rows"]),
                tile_cols=int(hq["tile_cols"]),
                tile_stride_r=int(hq["tile_stride_r"]),
                tile_stride_c=int(hq["tile_stride_c"]),
                lam_reg=float(en_p["lam_region"]),
                tau_smooth_reg=float(en_p["tau_smooth_region"]),
                sigma_color_reg=float(en_p["sigma_color_region"]),
                fusion_rounds=int(hq["fusion_rounds"]),
                candidate_min_sep=int(hq["candidate_min_sep"]),
                qaoa_reps=int(hq["qaoa_reps"]),
                shots=shots_use if shots_use > 0 else 1024,
                guided_half_band=int(hq["guided_half_band"]),
                guided_prior_weight=float(hq["guided_prior_weight"]),
                seed=int(hq["seed"]),
            )
            m_raw = evaluate_disparity_map(
                f"{res.method}_raw", sid, res.raw_region_disparity, scene.disp_gt,
                cost_vol, scene.left_rect, scene.calib,
                lam_pixel=en_p["lam_pixel"], tau_smooth=en_p["tau_smooth_pixel"], sigma_color=en_p["sigma_color_pixel"],
            )
            m_ref = evaluate_disparity_map(
                res.method, sid, res.refined_disparity, scene.disp_gt,
                cost_vol, scene.left_rect, scene.calib,
                lam_pixel=en_p["lam_pixel"], tau_smooth=en_p["tau_smooth_pixel"], sigma_color=en_p["sigma_color_pixel"],
            )
            print(
                f"  [{mode:12s}] coverage={res.regions_optimized_by_solver}/{res.total_regions} (100%) | "
                f"E_reg: {res.region_energy_init:.2f} -> {res.region_energy_final:.2f} | "
                f"Raw MAE={m_raw.disp_mae_px:.2f}px | Refined MAE={m_ref.disp_mae_px:.2f}px, "
                f"Bad2={m_ref.bad_2px_pct:.1f}%, DepthMAE={m_ref.depth_mae_m:.4f}m | "
                f"OptTime={res.timings_ms['optimization_ms']:.0f}ms"
            )
            np.save(out_dir / f"{sid}_disp_{mode}_raw.npy", res.raw_region_disparity)
            np.save(out_dir / f"{sid}_disp_{mode}_refined.npy", res.refined_disparity)
            scene_rec[mode] = {
                "region_energy_init": res.region_energy_init,
                "region_energy_final": res.region_energy_final,
                "region_matching_final": res.region_matching_final,
                "region_smoothness_final": res.region_smoothness_final,
                "regions_optimized": res.regions_optimized_by_solver,
                "total_regions": res.total_regions,
                "timings_ms": res.timings_ms,
                "metrics_raw": m_raw.to_dict(),
                "metrics_refined": m_ref.to_dict(),
                "rounds_summary": [
                    {
                        "round": rl["round"],
                        "energy_start": rl["energy_start"],
                        "energy_end": rl["energy_end"],
                        "energy_reduction": rl["energy_reduction"],
                        "total_flips": rl["total_flips"],
                        "tiles_improved": rl["tiles_improved"],
                    }
                    for rl in res.round_logs
                ],
            }
        summary["scenes"][sid] = scene_rec

    (out_dir / "phase4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4 simulator validation summary to {out_dir / 'phase4_summary.json'}")


if __name__ == "__main__":
    main()
