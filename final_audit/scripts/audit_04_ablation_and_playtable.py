"""Phase 4 (Controlled Quantum Ablation Study A-G) & Phase 7 (Root-Cause Investigation of Playtable,
Overlap Update Semantics, and Diagnostic Local Improvement Without Spending IBM RUs).

Isolates the EXACT contribution of:
  A0: Raw Fine Classical Local CUDA WTA (1,073 fine regions, ZERO MRF, ZERO refinement)
  A1: Raw Coarse Classical Local CUDA WTA projected to fine (ZERO MRF, ZERO refinement)
  B0: A0 + Identical Classical Refinement (Slanted Planes + +-4px CUDA subpixel, ZERO MRF / ZERO QPU)
  B1: A1 + Identical Classical Refinement (ZERO MRF / ZERO QPU)
  C : Classical init + Ideal QAOA (512 & 1024 shots) -> Raw / Post-Plane / Post-CUDA-Refine
  D : Classical init + Noisy QAOA (256 shots) -> Raw / Post-Plane / Post-CUDA-Refine
  E : Classical init + REAL IBM QPU (replayed bit-for-bit from archived ibm_kingston JSONs!) -> Raw / Post-Plane / Post-CUDA-Refine
  F : Classical init + Classical SA -> Raw / Post-Plane / Post-CUDA-Refine
  G : Classical init + Random Uniform 1,024 bitstrings (same energy guard!) -> Raw / Post-Plane / Post-CUDA-Refine

Also quantifies exact flip anatomy (% regions changed by QPU, % beneficial vs harmful flips)
and diagnoses Playtable's wide left-occlusion root cause + local simulator-only fix verification.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from stereo_qaoa.evaluation.metrics_v2 import evaluate_disparity_extended
from stereo_qaoa.pipeline.cuda_backend import compute_cost_volume_cuda, guided_refine_disparity_cuda
from stereo_qaoa.pipeline.preprocess import load_and_preprocess_scene
from stereo_qaoa.quantum.qaoa_solver import decode_counts_to_qubo
from stereo_qaoa.quantum.qubo import build_lattice_superpixels, build_overlapping_tiles, extract_candidate_modes
from stereo_qaoa.quantum.v2_hierarchical import (
    ScaleSpec,
    aggregate_lrc_weighted_region_costs,
    build_confidence_neighbor_proposal,
    build_weighted_fusion_tile_qubo,
    compute_local_lrc_weights,
    compute_weighted_region_mrf_energy,
    fit_local_slanted_planes,
    project_coarse_to_fine,
    run_v2_hierarchical_stereo,
)


def make_archived_ibm_replay_solver(scene_id: str, jobs_dir: Path):
    """Replay the EXACT archived real ibm_kingston measurement counts bit-for-bit without network calls."""
    lookup: dict[tuple[str, int, int], dict] = {}
    for jf in sorted(jobs_dir.glob(f"{scene_id}_*.json")):
        rec = json.loads(jf.read_text(encoding="utf-8"))
        scale = "coarse" if str(rec["scene_id"]).endswith("_coarse") else "fine"
        lookup[(scale, int(rec["round"]) - 1, int(rec["color_batch"]))] = rec

    def _solve(batch, scale_name: str, round_idx: int, color_idx: int):
        rec = lookup[(scale_name, round_idx, color_idx)]
        pubs = rec["pubs"]
        assert len(pubs) == len(batch), f"PUB count mismatch in replay {scene_id} {scale_name} r{round_idx} b{color_idx}"
        out = []
        for (tile, qubo), pub in zip(batch, pubs):
            assert int(pub["tile_id"]) == int(tile.tile_id), "Tile ID order mismatch in replay"
            bx, be, me, fp, _ = decode_counts_to_qubo(pub["all_counts"], qubo)
            out.append((bx, be, {"mean_energy": me, "feasible_shot_pct": fp}))
        return out, {"batch_exec_ms": 0.0, "angle_opt_ms": 0.0, "comm_ms": 0.0}

    return _solve


def make_random_uniform_solver(shots: int = 1024, seed: int = 42):
    """Control baseline: draw 1,024 uniform random bitstrings per 25-qubit tile and pick lowest QUBO energy."""
    def _solve(batch, scale_name: str, round_idx: int, color_idx: int):
        out = []
        for tile, qubo in batch:
            rng = np.random.default_rng(seed + round_idx * 10000 + color_idx * 1000 + tile.tile_id)
            X = rng.integers(0, 2, size=(shots, qubo.n_vars), dtype=np.uint8)
            E = qubo.evaluate_batch(X)
            idx = int(np.argmin(E))
            out.append((X[idx].copy(), float(E[idx]), {"mean_energy": float(E.mean())}))
        return out, {"batch_exec_ms": 0.0, "angle_opt_ms": 0.0, "comm_ms": 0.0}
    return _solve


def make_zero_flip_solver():
    """Returns all-zeros (keep initial candidate) for every tile — pure stay-only control."""
    def _solve(batch, scale_name: str, round_idx: int, color_idx: int):
        out = []
        for _, qubo in batch:
            z = np.zeros(qubo.n_vars, dtype=np.uint8)
            out.append((z, qubo.evaluate(z), {}))
        return out, {"batch_exec_ms": 0.0, "angle_opt_ms": 0.0, "comm_ms": 0.0}
    return _solve


def build_directional_bg_proposal(curr_disp: np.ndarray, u_weights: np.ndarray, graph) -> np.ndarray:
    """Phase 7 Diagnostic (local only): directional right-to-left background propagation for left-occluded regions."""
    prop = build_confidence_neighbor_proposal(curr_disp, u_weights, graph, n_steps=4)
    R, C = graph.grid_rows, graph.grid_cols
    grid_d = prop.reshape(R, C).copy()
    grid_u = u_weights.reshape(R, C)
    # Propagate right-to-left from confident columns into low-confidence left-border columns
    for r in range(R):
        for c in range(min(C - 2, 7), -1, -1):
            if grid_u[r, c] < 0.60:
                # Find nearest high-confidence pixel to the right on same row
                for cc in range(c + 1, min(C, c + 8)):
                    if grid_u[r, cc] >= 0.65:
                        grid_d[r, c] = grid_d[r, cc]
                        break
    return grid_d.ravel().astype(np.int32)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "final_audit" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = yaml.safe_load((root / "configs/datasets_v2.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text(encoding="utf-8"))
    v2_cfg = yaml.safe_load((root / "configs/experiments_v2.yaml").read_text(encoding="utf-8"))
    cv_p = exp_cfg["cost_volume"]
    en_p = exp_cfg["energy"]
    target_w = int(ds_cfg["target_width"])
    scales = [ScaleSpec(**s) for s in v2_cfg["scales"]]
    jobs_dir = root / "outputs/v2_ibm_qpu/jobs"

    ablation_all = {}
    playtable_diag = {}

    for sc in ds_cfg["scenes"]:
        sid = sc["id"]
        print(f"\n================ Phase 4 Controlled Ablation: {sid} ================")
        scene = load_and_preprocess_scene(
            sid, sc["dataset"], root / sc["dir"], target_w,
            sc["left"], sc["right"], sc["disp_gt"], sc["calib"], sc["baseline_unit"],
        )
        cost_L, cost_R, gpu_cost_ms, _ = compute_cost_volume_cuda(
            scene.left_rect, scene.right_rect, scene.num_disp, compute_right=True, **cv_p
        )
        lrc_mask, local_wta_px = compute_local_lrc_weights(cost_L, cost_R, lrc_thresh=2.0)

        # Build exact shared coarse and fine graphs & initial classical disparity solutions
        coarse_g = build_lattice_superpixels(scene.left_rect, 13, 17, compactness=14.0, sigma_color=25.0)
        fine_g = build_lattice_superpixels(scene.left_rect, 29, 37, compactness=14.0, sigma_color=25.0)
        rc_c, uw_c, _ = aggregate_lrc_weighted_region_costs(cost_L, coarse_g, lrc_mask=lrc_mask)
        rc_f, uw_f, _ = aggregate_lrc_weighted_region_costs(cost_L, fine_g, lrc_mask=lrc_mask)
        cands_c = extract_candidate_modes(rc_c, coarse_g, top_k=4, min_sep=4)
        cands_f = extract_candidate_modes(rc_f, fine_g, top_k=4, min_sep=4)

        init_coarse_reg = cands_c[:, 0].astype(np.int32)
        init_coarse_proj_fine = project_coarse_to_fine(init_coarse_reg, coarse_g, fine_g)
        init_fine_reg = cands_f[:, 0].astype(np.int32)

        def _eval_triplet(tag: str, reg_d: np.ndarray) -> dict:
            raw_img = reg_d[fine_g.labels].astype(np.float32)
            plane_img = fit_local_slanted_planes(reg_d, fine_g, scene.num_disp)
            ref_img, _ = guided_refine_disparity_cuda(
                cost_L, scene.left_rect, plane_img,
                half_band=int(v2_cfg["guided_half_band"]),
                prior_weight=float(v2_cfg["guided_prior_weight"]),
            )
            e_mrf, e_m, e_s = compute_weighted_region_mrf_energy(
                reg_d.astype(np.float64), rc_f, uw_f, fine_g, 0.065, 10.0, "huber_truncated"
            )
            m_raw = evaluate_disparity_extended(f"{tag}_raw", sid, raw_img, scene.disp_gt, cost_L, scene.left_rect, scene.calib, en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"])
            m_pln = evaluate_disparity_extended(f"{tag}_plane", sid, plane_img, scene.disp_gt, cost_L, scene.left_rect, scene.calib, en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"])
            m_ref = evaluate_disparity_extended(f"{tag}_ref", sid, ref_img, scene.disp_gt, cost_L, scene.left_rect, scene.calib, en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"])
            return {
                "fine_mrf_energy": round(e_mrf, 4),
                "raw_mae_px": m_raw.disp_mae_px,
                "raw_bad2_pct": m_raw.bad_2px_pct,
                "raw_depth_mae_m": m_raw.depth_mae_m,
                "plane_mae_px": m_pln.disp_mae_px,
                "plane_bad2_pct": m_pln.bad_2px_pct,
                "refined_mae_px": m_ref.disp_mae_px,
                "refined_bad2_pct": m_ref.bad_2px_pct,
                "refined_depth_mae_m": m_ref.depth_mae_m,
                "refined_non_occ_mae_px": m_ref.non_occ_mae_px,
                "refined_left_occ_mae_px": m_ref.left_occ_mae_px,
                "refined_boundary_mae_px": m_ref.boundary_mae_px,
                "refined_pixel_energy": m_ref.mean_energy_per_pixel,
            }

        # Config A & B: Initial classical solutions (both fine local WTA & coarse-projected WTA) before & after identical refinement
        cfg_A0_B0 = _eval_triplet("A0_B0_FineLocalInit", init_fine_reg)
        cfg_A1_B1 = _eval_triplet("A1_B1_CoarseProjInit", init_coarse_proj_fine)
        # Also evaluate pure pixel-level local WTA (no superpixels, no MRF) + same CUDA refine for context!
        m_px_wta_raw = evaluate_disparity_extended("RawPixelWTA", sid, local_wta_px.astype(np.float32), scene.disp_gt, cost_L, scene.left_rect, scene.calib, en_p["lam_pixel"], en_p["tau_smooth_pixel"], en_p["sigma_color_pixel"])

        def _run_cfg(mode: str, custom_solver=None, shots: int = 512) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
            res = run_v2_hierarchical_stereo(
                scene_id=sid, left_bgr=scene.left_rect, right_bgr=scene.right_rect,
                num_disp=scene.num_disp, scales=scales, solver_mode=mode,
                custom_batch_solver=custom_solver,
                use_lrc_confidence=bool(v2_cfg["use_lrc_confidence"]),
                use_slanted_planes=bool(v2_cfg["use_slanted_planes"]),
                penalty_type=str(v2_cfg["penalty_type"]),
                cost_L_precomputed=cost_L, cost_R_precomputed=cost_R,
                cost_gpu_ms_precomputed=gpu_cost_ms,
                qaoa_reps=1, shots=shots,
                guided_half_band=int(v2_cfg["guided_half_band"]),
                guided_prior_weight=float(v2_cfg["guided_prior_weight"]),
                seed=42, mps_bond_dim=int(v2_cfg["mps_bond_dim"]),
            )
            return _eval_triplet(mode, res.fine_region_disparities), res.fine_region_disparities, res.raw_disparity, res.refined_disparity

        cfg_E_qpu, reg_qpu, raw_qpu, ref_qpu = _run_cfg("qaoa_ibm_qpu", make_archived_ibm_replay_solver(sid, jobs_dir), shots=1024)
        # Verify bit-for-bit replay parity with originally archived v2 real IBM QPU .npy files!
        orig_raw = np.load(root / f"outputs/v2_ibm_qpu/{sid}_disp_v2_ibm_qpu_raw.npy")
        orig_ref = np.load(root / f"outputs/v2_ibm_qpu/{sid}_disp_v2_ibm_qpu_refined.npy")
        replay_raw_max_diff = float(np.max(np.abs(raw_qpu - orig_raw)))
        replay_ref_max_diff = float(np.max(np.abs(ref_qpu - orig_ref)))

        cfg_F_sa, reg_sa, _, _ = _run_cfg("classical_sa", None, shots=0)
        cfg_C512_ideal, reg_id512, _, _ = _run_cfg("qaoa_ideal", None, shots=512)
        cfg_C1024_ideal, reg_id1024, _, _ = _run_cfg("qaoa_ideal", None, shots=1024)
        cfg_D256_noisy, reg_ny256, _, _ = _run_cfg("qaoa_noisy", None, shots=256)
        cfg_G_rand, reg_rand, _, _ = _run_cfg("random_1024", make_random_uniform_solver(1024, 42), shots=1024)

        # Flip anatomy: compute per-region ground truth median disparity to measure exact beneficial vs harmful QPU flips!
        gt_reg = np.full(fine_g.num_regions, np.nan, dtype=np.float64)
        for r in range(fine_g.num_regions):
            m_r = (fine_g.labels == r) & np.isfinite(scene.disp_gt) & (scene.disp_gt > 0.5)
            if m_r.any():
                gt_reg[r] = float(np.median(scene.disp_gt[m_r]))
        valid_r = np.isfinite(gt_reg)

        def _flip_stats(base_reg: np.ndarray, new_reg: np.ndarray) -> dict:
            changed = (new_reg != base_reg) & valid_r
            e_old = np.abs(base_reg[changed] - gt_reg[changed])
            e_new = np.abs(new_reg[changed] - gt_reg[changed])
            improved = int((e_new < e_old - 1e-6).sum())
            worsened = int((e_new > e_old + 1e-6).sum())
            tied = int(changed.sum()) - improved - worsened
            return {
                "total_valid_regions": int(valid_r.sum()),
                "regions_changed": int(changed.sum()),
                "pct_regions_changed": round(float(changed.sum() / max(valid_r.sum(), 1) * 100.0), 2),
                "flips_improved_gt": improved,
                "flips_worsened_gt": worsened,
                "flips_tied": tied,
                "beneficial_flip_rate_pct": round(float(improved / max(improved + worsened, 1) * 100.0), 2),
                "mean_gt_err_change_on_flipped_px": round(float((e_new - e_old).mean()), 4) if changed.any() else 0.0,
            }

        # How much total improvement comes from Quantum MRF vs Slanted Planes vs +-4px CUDA Refinement?
        ablation_all[sid] = {
            "replay_verification": {
                "replay_raw_max_abs_diff_px": float(f"{replay_raw_max_diff:.3e}"),
                "replay_refined_max_abs_diff_px": float(f"{replay_ref_max_diff:.3e}"),
                "exact_bit_for_bit_replay": bool(replay_raw_max_diff < 1e-5 and replay_ref_max_diff < 1e-4),
            },
            "raw_pixel_local_wta_mae_px": m_px_wta_raw.disp_mae_px,
            "configs": {
                "A0_B0_FineLocalInit_NoMRF": cfg_A0_B0,
                "A1_B1_CoarseProjInit_NoMRF": cfg_A1_B1,
                "G_Random1024_Control": cfg_G_rand,
                "F_Classical_SA": cfg_F_sa,
                "C_Ideal_QAOA_512": cfg_C512_ideal,
                "C_Ideal_QAOA_1024": cfg_C1024_ideal,
                "D_Noisy_QAOA_256": cfg_D256_noisy,
                "E_Real_IBM_QPU_1024": cfg_E_qpu,
            },
            "qpu_flip_anatomy": {
                "qpu_vs_coarse_proj_init": _flip_stats(init_coarse_proj_fine, reg_qpu),
                "qpu_vs_fine_local_init": _flip_stats(init_fine_reg, reg_qpu),
                "qpu_vs_sa_disagreement": {
                    "regions_different_from_sa": int(((reg_qpu != reg_sa) & valid_r).sum()),
                    "pct_different_from_sa": round(float(((reg_qpu != reg_sa) & valid_r).sum() / max(valid_r.sum(), 1) * 100.0), 2),
                },
            },
            "stage_decomposition_deltas_px": {
                "qpu_mrf_gain_over_fine_init_raw": round(cfg_A0_B0["raw_mae_px"] - cfg_E_qpu["raw_mae_px"], 4),
                "qpu_mrf_gain_over_coarse_init_raw": round(cfg_A1_B1["raw_mae_px"] - cfg_E_qpu["raw_mae_px"], 4),
                "qpu_mrf_gain_over_fine_init_after_identical_refine": round(cfg_A0_B0["refined_mae_px"] - cfg_E_qpu["refined_mae_px"], 4),
                "qpu_mrf_gain_over_coarse_init_after_identical_refine": round(cfg_A1_B1["refined_mae_px"] - cfg_E_qpu["refined_mae_px"], 4),
                "qpu_gain_over_random1024_raw": round(cfg_G_rand["raw_mae_px"] - cfg_E_qpu["raw_mae_px"], 4),
                "qpu_gain_over_random1024_refined": round(cfg_G_rand["refined_mae_px"] - cfg_E_qpu["refined_mae_px"], 4),
                "plane_fit_gain_on_qpu": round(cfg_E_qpu["raw_mae_px"] - cfg_E_qpu["plane_mae_px"], 4),
                "cuda_refine_gain_on_qpu": round(cfg_E_qpu["plane_mae_px"] - cfg_E_qpu["refined_mae_px"], 4),
                "total_post_refine_gain_on_qpu": round(cfg_E_qpu["raw_mae_px"] - cfg_E_qpu["refined_mae_px"], 4),
            },
        }
        print(
            f"  Replay diff={replay_raw_max_diff:.1e} | "
            f"NoMRF_Fine(raw={cfg_A0_B0['raw_mae_px']:.3f} -> ref={cfg_A0_B0['refined_mae_px']:.3f}) | "
            f"NoMRF_Coarse(raw={cfg_A1_B1['raw_mae_px']:.3f} -> ref={cfg_A1_B1['refined_mae_px']:.3f}) | "
            f"Rand1024(raw={cfg_G_rand['raw_mae_px']:.3f} -> ref={cfg_G_rand['refined_mae_px']:.3f}) | "
            f"REAL_QPU(raw={cfg_E_qpu['raw_mae_px']:.3f} -> pln={cfg_E_qpu['plane_mae_px']:.3f} -> ref={cfg_E_qpu['refined_mae_px']:.3f}) | "
            f"SA(raw={cfg_F_sa['raw_mae_px']:.3f} -> ref={cfg_F_sa['refined_mae_px']:.3f})"
        )

        # Phase 7 Root-Cause Diagnostic on Playtable (100% local, zero IBM RUs!)
        if sid == "Playtable":
            H, W = scene.left_rect.shape[:2]
            gt_v = np.isfinite(scene.disp_gt) & (scene.disp_gt > 0.5)
            xx = np.broadcast_to(np.arange(W)[None, :], (H, W))
            err_q = np.abs(ref_qpu - scene.disp_gt)
            bands = {}
            for name, m_b in [
                ("left_border_x_0_to_65", gt_v & (xx < 65)),
                ("left_mid_x_65_to_130", gt_v & (xx >= 65) & (xx < 130)),
                ("interior_x_130_to_W", gt_v & (xx >= 130)),
                ("true_left_occluded_x_lt_gt", gt_v & (xx < scene.disp_gt)),
                ("non_occluded_x_ge_gt", gt_v & (xx >= scene.disp_gt)),
            ]:
                bands[name] = {
                    "pixels": int(m_b.sum()),
                    "pct_of_gt": round(float(m_b.sum() / gt_v.sum() * 100.0), 2),
                    "qpu_mae_px": round(float(err_q[m_b].mean()), 4),
                    "pct_of_total_abs_error": round(float(err_q[m_b].sum() / err_q[gt_v].sum() * 100.0), 2),
                }

            # Local diagnostic test: (1) directional right-to-left background proposal in Round 2 (local SA & Ideal QAOA)
            # AND (2) true coordinate-descent overlap update (updating cand0 per batch & reverting x_i=0)
            # Runs strictly locally in memory, zero IBM RUs, original v2 files untouched!
            from stereo_qaoa.quantum.exact_and_classical_qubo import solve_qubo_sa
            from stereo_qaoa.quantum.qaoa_solver import run_qaoa_aer

            def _run_playtable_diagnostic(solver_type: str, use_dir_bg: bool, true_coord_descent: bool) -> dict:
                # Start from exact coarse_g -> fine_g using identical setup
                prev_d = init_coarse_reg.copy()
                # Coarse round 1
                c_tiles = build_overlapping_tiles(13, 17, 5, 5, 4, 4)
                c_groups = {k: [t for t in c_tiles if t.color_batch == k] for k in range(4)}
                cand1_c = cands_c[:, 1].astype(np.int32)
                for cb in range(4):
                    cand0_c = prev_d.copy() if true_coord_descent else init_coarse_reg
                    for t in c_groups[cb]:
                        q = build_weighted_fusion_tile_qubo(t.node_ids, cand0_c, cand1_c, prev_d, rc_c, uw_c, coarse_g, 0.065, 10.0, "huber_truncated")
                        bx, be = (solve_qubo_sa(q, 20, 180, 42 + t.tile_id).best_x, solve_qubo_sa(q, 20, 180, 42 + t.tile_id).best_energy) if solver_type == "sa" else (lambda r: (r.best_x, r.best_energy))(run_qaoa_aer(q, 1, 512, False, seed=42 + t.tile_id, mps_bond_dim=12))
                        if be < q.evaluate(np.zeros(q.n_vars, dtype=np.uint8)) - 1e-12:
                            for li, gr in enumerate(t.node_ids):
                                if true_coord_descent:
                                    prev_d[int(gr)] = int(cand1_c[int(gr)]) if bx[li] == 1 else int(cand0_c[int(gr)])
                                elif bx[li] == 1:
                                    prev_d[int(gr)] = int(cand1_c[int(gr)])

                curr_f = project_coarse_to_fine(prev_d, coarse_g, fine_g)
                f_tiles = build_overlapping_tiles(29, 37, 5, 5, 4, 4)
                f_groups = {k: [t for t in f_tiles if t.color_batch == k] for k in range(4)}
                for r_idx in range(2):
                    base_r = curr_f.copy()
                    if r_idx == 0:
                        cand1_f = cands_f[:, 0].astype(np.int32)
                    else:
                        cand1_f = build_directional_bg_proposal(curr_f, uw_f, fine_g) if use_dir_bg else build_confidence_neighbor_proposal(curr_f, uw_f, fine_g, n_steps=4)
                    for cb in range(4):
                        cand0_f = curr_f.copy() if true_coord_descent else base_r
                        for t in f_groups[cb]:
                            q = build_weighted_fusion_tile_qubo(t.node_ids, cand0_f, cand1_f, curr_f, rc_f, uw_f, fine_g, 0.065, 10.0, "huber_truncated")
                            if solver_type == "sa":
                                sol = solve_qubo_sa(q, 20, 180, 42 + r_idx * 1000 + t.tile_id)
                                bx, be = sol.best_x, sol.best_energy
                            else:
                                sol = run_qaoa_aer(q, 1, 512, False, seed=42 + r_idx * 1000 + t.tile_id, mps_bond_dim=12)
                                bx, be = sol.best_x, sol.best_energy
                            if be < q.evaluate(np.zeros(q.n_vars, dtype=np.uint8)) - 1e-12:
                                for li, gr in enumerate(t.node_ids):
                                    if true_coord_descent:
                                        curr_f[int(gr)] = int(cand1_f[int(gr)]) if bx[li] == 1 else int(cand0_f[int(gr)])
                                    elif bx[li] == 1:
                                        curr_f[int(gr)] = int(cand1_f[int(gr)])
                return _eval_triplet(f"diag_{solver_type}_dir{int(use_dir_bg)}_cd{int(true_coord_descent)}", curr_f)

            playtable_diag = {
                "spatial_error_breakdown_real_qpu": bands,
                "local_diagnostic_experiments_zero_ru": {
                    "sa_v2_or_merge_baseline": _run_playtable_diagnostic("sa", use_dir_bg=False, true_coord_descent=False),
                    "sa_true_coord_descent_only": _run_playtable_diagnostic("sa", use_dir_bg=False, true_coord_descent=True),
                    "sa_directional_bg_proposal": _run_playtable_diagnostic("sa", use_dir_bg=True, true_coord_descent=True),
                    "ideal_qaoa_directional_bg_proposal": _run_playtable_diagnostic("ideal", use_dir_bg=True, true_coord_descent=True),
                },
            }
            print("  [Phase 7 Playtable Root-Cause]:")
            print(f"    Left-occ (x<gt) = {bands['true_left_occluded_x_lt_gt']['pct_of_gt']}% of pixels, causes {bands['true_left_occluded_x_lt_gt']['pct_of_total_abs_error']}% of TOTAL error! (MAE={bands['true_left_occluded_x_lt_gt']['qpu_mae_px']}px)")
            d_base = playtable_diag["local_diagnostic_experiments_zero_ru"]["sa_v2_or_merge_baseline"]
            d_cd = playtable_diag["local_diagnostic_experiments_zero_ru"]["sa_true_coord_descent_only"]
            d_bg_sa = playtable_diag["local_diagnostic_experiments_zero_ru"]["sa_directional_bg_proposal"]
            d_bg_id = playtable_diag["local_diagnostic_experiments_zero_ru"]["ideal_qaoa_directional_bg_proposal"]
            print(
                f"    Diagnostic (zero RU): SA_v2={d_base['refined_mae_px']}px -> SA_TrueCD={d_cd['refined_mae_px']}px -> "
                f"SA_DirBG={d_bg_sa['refined_mae_px']}px (LeftOcc={d_bg_sa['refined_left_occ_mae_px']}px) | "
                f"IdealQAOA_DirBG={d_bg_id['refined_mae_px']}px (LeftOcc={d_bg_id['refined_left_occ_mae_px']}px)"
            )

    out = {"ablation_by_scene": ablation_all, "playtable_phase7_diagnosis": playtable_diag}
    (out_dir / "phase4_ablation_and_phase7_diag.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4 ablation & Phase 7 diagnostic to {out_dir / 'phase4_ablation_and_phase7_diag.json'}")


if __name__ == "__main__":
    main()
