"""Phase 3 Formulation Research & Ablation Benchmark:
  Part A: Tile scaling & QAOA depth (25q, 36q, 49q, 64q; p=1 vs p=2) on FakeKingston ISA + Aer MPS
  Part B: Systematic ablation of 8 stereo optimization formulations on Motorcycle (baseline v1 vs LRC,
          slanted planes, higher-res single-scale, hierarchical coarse-to-fine 221->806 / 775 / 1044, Huber)
          evaluated identically with Classical SA and Ideal QAOA (plus Noisy QAOA on top finalists).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from qiskit_ibm_runtime.fake_provider import FakeKingston

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stereo_qaoa.evaluation.metrics import evaluate_disparity_map
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.quantum.exact_and_classical_qubo import solve_qubo_sa
from stereo_qaoa.quantum.ibm_hardware import transpile_and_estimate_qpu_cost
from stereo_qaoa.quantum.qaoa_solver import run_qaoa_aer
from stereo_qaoa.quantum.qubo import build_lattice_superpixels, build_overlapping_tiles, extract_candidate_modes
from stereo_qaoa.quantum.v2_hierarchical import (
    ScaleSpec,
    aggregate_lrc_weighted_region_costs,
    build_weighted_fusion_tile_qubo,
    compute_local_lrc_weights,
    run_v2_hierarchical_stereo,
)


def run_tile_scaling_and_depth_study(scene, cost_L, cost_R, exp_cfg) -> list[dict]:
    """Part A: Measure real Heron R2 ISA depth/CZ count & noisy QAOA fidelity vs tile size (25q..64q)."""
    print("=== Phase 3A: Heron R2 Tile Scaling (25q, 36q, 49q, 64q) & Depth (p=1 vs p=2) ===")
    lrc_mask, _ = compute_local_lrc_weights(cost_L, cost_R, lrc_thresh=2.0)
    bk = FakeKingston()

    configs = [
        ("5x5_25q_p1", 25, 33, 5, 5, 4, 4, 1),
        ("6x6_36q_p1", 26, 31, 6, 6, 5, 5, 1),
        ("6x6_36q_p2", 26, 31, 6, 6, 5, 5, 2),
        ("7x7_49q_p1", 25, 31, 7, 7, 6, 6, 1),
        ("7x8_56q_p1", 25, 36, 7, 8, 6, 7, 1),
    ]
    rows = []
    for label, gr, gc, tr, tc, sr, sc, reps in configs:
        graph = build_lattice_superpixels(scene.left_rect, gr, gc, compactness=14.0, sigma_color=25.0)
        reg_costs, u_w, _ = aggregate_lrc_weighted_region_costs(cost_L, graph, lrc_mask=lrc_mask)
        cands = extract_candidate_modes(reg_costs, graph, top_k=4, min_sep=4)
        tiles = build_overlapping_tiles(gr, gc, tr, tc, sr, sc)
        # Pick 3 representative center/edge tiles to evaluate ISA transpilation + SA vs Ideal vs Noisy fidelity
        sample_tiles = [tiles[len(tiles) // 2], tiles[0], tiles[len(tiles) // 3]]
        qubos = [
            build_weighted_fusion_tile_qubo(
                t.node_ids, cands[:, 0], cands[:, 1], cands[:, 0], reg_costs, u_w, graph, lam_reg=0.055, tau_smooth=10.0
            )
            for t in sample_tiles
        ]
        isa_est = transpile_and_estimate_qpu_cost(bk, qubos, reps=reps, shots=1024, optimization_level=3)

        # Measure energy reduction retention (SA vs Ideal QAOA vs Noisy Heron QAOA) on center tile
        q0 = qubos[0]
        e_stay = q0.evaluate(np.zeros(q0.n_vars, dtype=np.uint8))
        sa = solve_qubo_sa(q0, num_reads=24, num_sweeps=220, seed=42)
        sa_gain = max(e_stay - sa.best_energy, 1e-6)

        # Ideal & Noisy MPS (bond_dim=12 for 49q/64q speed)
        bd = 16 if q0.n_vars <= 36 else 12
        shots_sim = 512 if q0.n_vars <= 36 else 256
        id_res = run_qaoa_aer(q0, reps=reps, shots=shots_sim, noisy=False, seed=42, mps_bond_dim=bd)
        ns_res = run_qaoa_aer(q0, reps=reps, shots=shots_sim, noisy=True, seed=42, mps_bond_dim=bd)

        id_ret = round(100.0 * (e_stay - id_res.best_energy) / sa_gain, 1)
        ns_ret = round(100.0 * (e_stay - ns_res.best_energy) / sa_gain, 1)

        rec = {
            "config": label,
            "grid": f"{gr}x{gc}={gr*gc}",
            "num_regions": gr * gc,
            "tile": f"{tr}x{tc}",
            "qubits": tr * tc,
            "num_tiles_per_round": len(tiles),
            "qaoa_reps": reps,
            "isa_depth_mean": isa_est["isa_depth_mean"],
            "isa_2q_depth_mean": isa_est["isa_2q_depth_mean"],
            "isa_2q_gates_mean": isa_est["isa_2q_gates_mean"],
            "e_stay": round(e_stay, 4),
            "sa_best_e": round(sa.best_energy, 4),
            "ideal_best_e": round(id_res.best_energy, 4),
            "noisy_best_e": round(ns_res.best_energy, 4),
            "ideal_gain_retention_pct": id_ret,
            "noisy_gain_retention_pct": ns_ret,
            "est_ru_per_round": round(0.055 * 4 * (len(tiles) / 16.0 + 0.5), 3),
        }
        rows.append(rec)
        print(
            f"  [{label:11s}] {gr*gc:4d} regs ({len(tiles):2d} tiles) | "
            f"ISA depth={rec['isa_depth_mean']:5.1f}, 2Q depth={rec['isa_2q_depth_mean']:4.1f}, CZ={rec['isa_2q_gates_mean']:5.1f} | "
            f"Retained gain: Ideal={id_ret:5.1f}%, Noisy={ns_ret:5.1f}%"
        )
    return rows


def run_formulation_ablation(scene, cost_L, cost_R, gpu_cost_ms, exp_cfg) -> list[dict]:
    """Part B: Compare 8 formulations on identical Motorcycle data using Classical SA and Ideal QAOA."""
    print("\n=== Phase 3B: Stereo Formulation Ablation on Motorcycle (720x486, D=80) ===")
    en_p = exp_cfg["energy"]
    gt = scene.disp_gt

    formulations = [
        (
            "F0_v1_Baseline_221",
            [ScaleSpec("coarse", 13, 17, 5, 5, 4, 4, rounds=2, lam_reg=0.045)],
            False, False, "truncated_linear", 4,
        ),
        (
            "F1_Coarse221_LRC_Planes",
            [ScaleSpec("coarse", 13, 17, 5, 5, 4, 4, rounds=2, lam_reg=0.065)],
            True, True, "truncated_linear", 3,
        ),
        (
            "F2_Fine546_36q_Single",
            [ScaleSpec("fine", 21, 26, 6, 6, 5, 5, rounds=2, lam_reg=0.065)],
            True, True, "truncated_linear", 3,
        ),
        (
            "F3_Fine806_36q_Single",
            [ScaleSpec("fine", 26, 31, 6, 6, 5, 5, rounds=2, lam_reg=0.065)],
            True, True, "truncated_linear", 3,
        ),
        (
            "F4a_Hier_221to825_25q",
            [
                ScaleSpec("coarse", 13, 17, 5, 5, 4, 4, rounds=1, lam_reg=0.065),
                ScaleSpec("fine", 25, 33, 5, 5, 4, 4, rounds=2, lam_reg=0.065),
            ],
            True, True, "truncated_linear", 3,
        ),
        (
            "F4b_Hier_221to806_36q",
            [
                ScaleSpec("coarse", 13, 17, 5, 5, 4, 4, rounds=1, lam_reg=0.065),
                ScaleSpec("fine", 26, 31, 6, 6, 5, 5, rounds=2, lam_reg=0.065),
            ],
            True, True, "truncated_linear", 3,
        ),
        (
            "F5_Hier_221to775_49q",
            [
                ScaleSpec("coarse", 13, 17, 5, 5, 4, 4, rounds=1, lam_reg=0.065),
                ScaleSpec("fine", 25, 31, 7, 7, 6, 6, rounds=2, lam_reg=0.065),
            ],
            True, True, "truncated_linear", 3,
        ),
        (
            "F6_Hier_221to900_56q",
            [
                ScaleSpec("coarse", 13, 17, 5, 5, 4, 4, rounds=1, lam_reg=0.065),
                ScaleSpec("fine", 25, 36, 7, 8, 6, 7, rounds=2, lam_reg=0.065),
            ],
            True, True, "truncated_linear", 3,
        ),
        (
            "F7_Hier_221to825_25q_Huber",
            [
                ScaleSpec("coarse", 13, 17, 5, 5, 4, 4, rounds=1, lam_reg=0.065),
                ScaleSpec("fine", 25, 33, 5, 5, 4, 4, rounds=2, lam_reg=0.065),
            ],
            True, True, "huber_truncated", 3,
        ),
    ]

    results = []
    for fname, scales, use_lrc, use_planes, ptype, hband in formulations:
        # Run Classical SA + Ideal QAOA on exact same formulation
        for smode in ("classical_sa", "qaoa_ideal"):
            max_q = max(s.tile_rows * s.tile_cols for s in scales)
            bd = 16 if max_q <= 36 else 12
            shots_use = 512 if max_q <= 36 else 256
            res = run_v2_hierarchical_stereo(
                scene_id="Motorcycle",
                left_bgr=scene.left_rect,
                right_bgr=scene.right_rect,
                num_disp=scene.num_disp,
                scales=scales,
                solver_mode=smode,
                use_lrc_confidence=use_lrc,
                use_slanted_planes=use_planes,
                penalty_type=ptype,
                cost_L_precomputed=cost_L,
                cost_R_precomputed=cost_R,
                cost_gpu_ms_precomputed=gpu_cost_ms,
                qaoa_reps=1,
                shots=shots_use,
                guided_half_band=hband,
                mps_bond_dim=bd,
            )
            m_raw = evaluate_disparity_map(
                f"{fname}_{smode}_raw", "Motorcycle", res.raw_disparity, gt, cost_L, scene.left_rect, scene.calib,
                en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
            )
            m_ref = evaluate_disparity_map(
                f"{fname}_{smode}", "Motorcycle", res.refined_disparity, gt, cost_L, scene.left_rect, scene.calib,
                en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"],
            )
            row = {
                "formulation": fname,
                "solver": smode,
                "fine_regions": res.fine_regions_total,
                "total_circuits": res.total_circuits_executed,
                "max_tile_qubits": max_q,
                "fine_e_init": res.fine_energy_init,
                "fine_e_final": res.fine_energy_final,
                "raw_mae_px": m_raw.disp_mae_px,
                "raw_bad2_pct": m_raw.bad_2px_pct,
                "ref_mae_px": m_ref.disp_mae_px,
                "ref_rmse_px": m_ref.disp_rmse_px,
                "ref_bad1_pct": m_ref.bad_1px_pct,
                "ref_bad2_pct": m_ref.bad_2px_pct,
                "ref_depth_mae_m": m_ref.depth_mae_m,
                "pixel_energy_per_px": m_ref.mean_energy_per_pixel,
                "opt_ms": res.timings_ms["optimization_ms"],
            }
            results.append(row)
            print(
                f"  {fname:26s} | {smode:12s} | regs={res.fine_regions_total:4d} circs={res.total_circuits_executed:2d} | "
                f"RawMAE={m_raw.disp_mae_px:5.2f} -> RefMAE={m_ref.disp_mae_px:5.2f}px | "
                f"Bad2={m_ref.bad_2px_pct:5.2f}% | DepthMAE={m_ref.depth_mae_m:.4f}m | E={m_ref.mean_energy_per_pixel:.4f}"
            )
    return results


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ds_cfg = yaml.safe_load((root / "configs/datasets.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))
    out_dir = root / "outputs/v2_formulation_study"
    out_dir.mkdir(parents=True, exist_ok=True)

    sc = ds_cfg["scenes"][0]  # Motorcycle baseline
    scene = load_and_preprocess_scene(
        sc["id"], sc["dataset"], root / sc["dir"], int(ds_cfg["target_width"]),
        sc["left"], sc["right"], sc["disp_gt"], sc["calib"], sc["baseline_unit"],
    )
    cost_L, cost_R, gpu_cost_ms, _ = compute_cost_volume_cuda(
        scene.left_rect, scene.right_rect, scene.num_disp, compute_right=True, **exp_cfg["cost_volume"]
    )
    print(f"Computed dual-view CUDA cost volumes (L & R) for Motorcycle in {gpu_cost_ms:.2f} ms")

    scaling_rows = run_tile_scaling_and_depth_study(scene, cost_L, cost_R, exp_cfg)
    ablation_rows = run_formulation_ablation(scene, cost_L, cost_R, gpu_cost_ms, exp_cfg)

    pd.DataFrame(scaling_rows).to_csv(out_dir / "tile_scaling_study.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(out_dir / "formulation_ablation.csv", index=False)
    (out_dir / "phase3_formulation_study.json").write_text(
        json.dumps({"tile_scaling": scaling_rows, "formulation_ablation": ablation_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved Phase 3 formulation study to {out_dir}")


if __name__ == "__main__":
    main()
